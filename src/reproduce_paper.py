import os, math, time, json, hashlib, platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy import signal
from scipy.ndimage import map_coordinates
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, precision_recall_fscore_support, jaccard_score
import sklearn
import matplotlib.pyplot as plt
import librosa

SEED=20260821
ROOT=Path(os.environ.get('IJET_MPSR_OUTPUT_DIR','reproduction_output'))
TAB=ROOT/'tables'; FIG=ROOT/'figures'; MAN=ROOT/'manifest'
for p in [ROOT,TAB,FIG,MAN]: p.mkdir(parents=True,exist_ok=True)

class CFG:
    sr=16000; n_fft=512; hop=128; win=512
    eps_log=1e-10; eps_energy=1e-12; eps_map=1e-12
    scales=(16,32,64); aspect_grid=(0.50,0.75,1.00,1.50,2.00)
    hop_fraction=.50; null_channels=('identity','gain_mild','noise35')
    operating_quantile=.99; file_false_alarm_alpha=.05
    local_fraction=.12; qim_delta=.12

if os.environ.get('ASPECT_GRID'):
    CFG.aspect_grid=tuple(float(x) for x in os.environ['ASPECT_GRID'].split(','))

# ---------------- synthetic data / split ----------------
def synthetic_records():
    sr=CFG.sr; t=np.arange(sr*6)/sr; rg=np.random.default_rng(SEED+9)
    def norm(x): return .1*x/(np.sqrt(np.mean(x*x))+1e-12)
    items={
      'tone':norm(np.sin(2*np.pi*440*t)),
      'harmonic':norm(sum(np.sin(2*np.pi*180*k*t)/k for k in range(1,9))),
      'chirp_up':norm(signal.chirp(t,120,6,3600)),
      'chirp_down':norm(signal.chirp(t,3500,6,180)),
      'amfm':norm((1+.5*np.sin(2*np.pi*2*t))*np.sin(2*np.pi*(450+100*np.sin(2*np.pi*.4*t))*t)),
      'colored':norm(signal.lfilter([1],[1,-.92],rg.normal(size=len(t)))),
      'events':norm(np.sin(2*np.pi*300*t)*(t<2)+.5*np.sin(2*np.pi*1300*t)*((t>2.5)&(t<4))),
      'noise_burst':norm(np.exp(-.5*((t-3)/.08)**2)*rg.normal(size=len(t)))
    }
    rec=[{'id':f'synthetic::{k}','domain':'synthetic','y':v,'sr':sr} for k,v in items.items()]
    return sorted(rec,key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())
records=synthetic_records()
SPLIT={'development':records[:2],'calibration':records[2:4],'test':records[4:]}
print('SPLIT', {k:[r['id'] for r in v] for k,v in SPLIT.items()}, flush=True)

# ---------------- signal front end ----------------
def stft(y):
    return librosa.stft(y,n_fft=CFG.n_fft,hop_length=CFG.hop,win_length=CFG.win,window='hann',center=True)
def logpower(y):
    X=stft(y); return np.log(np.abs(X)**2+CFG.eps_log)
LP_REF={r['id']:logpower(r['y']) for r in records}

# ---------------- normalized WHT ----------------
def is_pow2(n): return n>0 and (n&(n-1))==0
def fwht1(x,axis=-1):
    x=np.asarray(x,float); n=x.shape[axis]
    if not is_pow2(n): raise ValueError(n)
    y=np.swapaxes(x.copy(),axis,-1); shp=y.shape; y=y.reshape(-1,n)
    h=1
    while h<n:
        z=y.reshape(y.shape[0],-1,2*h)
        a=z[...,:h].copy(); b=z[...,h:2*h].copy()
        z[...,:h]=a+b; z[...,h:2*h]=a-b
        y=z.reshape(y.shape[0],n); h*=2
    y/=np.sqrt(n)
    return np.swapaxes(y.reshape(shp),-1,axis)
def fwht2_batch(X): return fwht1(fwht1(X,-2),-1)

def wht_structural_energy_batch(Z):
    C=fwht2_batch(Z); M,N=Z.shape[-2:]
    erad=np.sum(C[:,1:,0]**2,axis=1)/max(M-1,1)
    eang=np.sum(C[:,0,1:]**2,axis=1)/max(N-1,1)
    eint=np.sum(C[:,1:,1:]**2,axis=(1,2))/max((M-1)*(N-1),1)
    return erad,eang,eint

def direct_energy_batch(Z):
    M,N=Z.shape[-2:]
    g=Z.mean(axis=(1,2),keepdims=True); rm=Z.mean(axis=2,keepdims=True); cm=Z.mean(axis=1,keepdims=True)
    rad=np.broadcast_to(rm-g,Z.shape); ang=np.broadcast_to(cm-g,Z.shape); inter=Z-g-rad-ang
    return (np.sum(rad*rad,axis=(1,2))/max(M-1,1),
            np.sum(ang*ang,axis=(1,2))/max(N-1,1),
            np.sum(inter*inter,axis=(1,2))/max((M-1)*(N-1),1))

# Proposition 2 makes this exactly equivalent to the WHT projector energies.
# Use the direct ANOVA formula as the fast numerical backend; a WHT equality control is exported below.
def structural_energy_batch(Z):
    return direct_energy_batch(Z)

# ---------------- corrected aspect-aware geometry ----------------
def even_round(x): return max(4,2*int(round(float(x)/2)))
def aspect_patch_shape(scale,aspect):
    return even_round(scale/np.sqrt(aspect)), even_round(scale*np.sqrt(aspect))

def common_centers(shape,scales,aspect):
    H,W=shape; hs=[aspect_patch_shape(s,aspect)[0] for s in scales]; ws=[aspect_patch_shape(s,aspect)[1] for s in scales]
    mh,mw=max(hs),max(ws); step=max(4,min(scales)//2)
    return np.array([(i,j) for i in range(mh//2,H-mh//2+1,step) for j in range(mw//2,W-mw//2+1,step)],dtype=int)

def extract_batch(D,centers,h,w):
    roff=np.arange(-h//2,h//2); coff=np.arange(-w//2,w//2)
    rr=centers[:,0,None,None]+roff[None,:,None]; cc=centers[:,1,None,None]+coff[None,None,:]
    return D[rr,cc]

_sampler_cache={}
def bilinear_sampler(h,w,out_h,out_w,kind='polar',area_uniform=True):
    key=(h,w,out_h,out_w,kind,area_uniform)
    if key in _sampler_cache: return _sampler_cache[key]
    if kind=='polar':
        u=(np.arange(out_h)+.5)/out_h; v=(np.arange(out_w)+.5)/out_w
        r=np.sqrt(u) if area_uniform else u; th=2*np.pi*v; rr,tt=np.meshgrid(r,th,indexing='ij')
        x=rr*np.cos(tt); y=rr*np.sin(tt); row=(y+1)*.5*(h-1); col=(x+1)*.5*(w-1)
    elif kind=='cart':
        row=np.linspace(0,h-1,out_h)[:,None]*np.ones((1,out_w)); col=np.ones((out_h,1))*np.linspace(0,w-1,out_w)[None,:]
    else: raise ValueError(kind)
    r0=np.floor(row).astype(int); c0=np.floor(col).astype(int); r1=np.minimum(r0+1,h-1); c1=np.minimum(c0+1,w-1)
    fr=row-r0; fc=col-c0
    tup=(r0.ravel(),r1.ravel(),c0.ravel(),c1.ravel(),((1-fr)*(1-fc)).ravel(),((1-fr)*fc).ravel(),(fr*(1-fc)).ravel(),(fr*fc).ravel())
    _sampler_cache[key]=tup; return tup

def resample_batch(P,out_size,kind='polar',area_uniform=True,chunk=128):
    n,h,w=P.shape; r0,r1,c0,c1,w00,w01,w10,w11=bilinear_sampler(h,w,out_size,out_size,kind,area_uniform)
    out=np.empty((n,out_size*out_size),float)
    for a in range(0,n,chunk):
        b=min(a+chunk,n); Q=P[a:b]
        out[a:b]=Q[:,r0,c0]*w00+Q[:,r0,c1]*w01+Q[:,r1,c0]*w10+Q[:,r1,c1]*w11
    return out.reshape(n,out_size,out_size)

def disk_mask(n):
    yy,xx=np.meshgrid(np.linspace(-1,1,n),np.linspace(-1,1,n),indexing='ij'); return (xx*xx+yy*yy)<=1

def inverse_polar(Z,out_shape,area_uniform=True,order=1):
    H,W=out_shape; M,N=Z.shape
    yy,xx=np.meshgrid(np.linspace(-1,1,H),np.linspace(-1,1,W),indexing='ij'); rad=np.sqrt(xx*xx+yy*yy); inside=rad<=1
    r=np.minimum(rad,1-1e-12); th=np.mod(np.arctan2(yy,xx),2*np.pi); u=r*r if area_uniform else r; v=th/(2*np.pi)
    row=u*M-.5; col=v*N-.5; Zp=np.concatenate([Z[:,-1:],Z,Z[:,:1]],axis=1)
    out=map_coordinates(Zp,np.vstack([row.ravel(),(col+1).ravel()]),order=order,mode='nearest').reshape(H,W)
    return out,inside

def polar_roundtrip(P,out_size):
    Z=resample_batch(P[None,:,:],out_size,'polar',True)[0]; R,inside=inverse_polar(Z,P.shape,True,1); return np.where(inside,R,P)

def geometry_audit(scale,aspect):
    h,w=aspect_patch_shape(scale,aspect); r0,r1,c0,c1,*_=bilinear_sampler(h,w,scale,scale,'polar',True)
    valid=(r0>=0)&(r1<h)&(c0>=0)&(c1<w)
    return {'scale':scale,'aspect':aspect,'source_H':h,'source_W':w,'out_of_bounds_fraction':float(1-valid.mean())}

# ---------------- multiscale feature map ----------------
FEATURE_NAMES=[]
for s in CFG.scales:
    FEATURE_NAMES += [f'log_erad_s{s}',f'log_eang_s{s}',f'log_eint_s{s}',f'log_estr_s{s}',f'prad_s{s}',f'pang_s{s}',f'pint_s{s}']
FEATURE_NAMES += ['log_cross_scale']

def multiscale_features(L0,L1,aspect):
    T=min(L0.shape[1],L1.shape[1]); D=L1[:,:T]-L0[:,:T]; centers=common_centers(D.shape,CFG.scales,aspect)
    if not len(centers): return pd.DataFrame(),D.shape
    cols={}; sig=[]
    for s in CFG.scales:
        h,w=aspect_patch_shape(s,aspect); P=extract_batch(D,centers,h,w); Z=resample_batch(P,s,'polar',True); er,ea,ei=structural_energy_batch(Z)
        estr=er+ea+ei; den=estr+CFG.eps_energy; pr,pa,pi=er/den,ea/den,ei/den
        for k,v in [('erad',er),('eang',ea),('eint',ei),('estr',estr),('prad',pr),('pang',pa),('pint',pi)]: cols[f'{k}_s{s}']=v
        sig.append(np.column_stack([pr,pa,pi]))
    c=np.zeros(len(centers))
    for i in range(len(sig)):
        for j in range(i+1,len(sig)): c+=np.sum((sig[i]-sig[j])**2,axis=1)
    df=pd.DataFrame({'fi':centers[:,0],'ti':centers[:,1],**cols,'cross_scale_consistency':c}); _,mw=aspect_patch_shape(max(CFG.scales),aspect); df['temporal_half_support_frames']=mw/2
    return df,D.shape

def model_matrix(df):
    arr=[]
    for s in CFG.scales:
        for b in ['erad','eang','eint','estr']: arr.append(np.log10(np.maximum(df[f'{b}_s{s}'].to_numpy(float),0)+CFG.eps_energy))
        for b in ['prad','pang','pint']: arr.append(df[f'{b}_s{s}'].to_numpy(float))
    arr.append(np.log10(np.maximum(df.cross_scale_consistency.to_numpy(float),0)+1e-8)); return np.column_stack(arr)

# ---------------- edits / labels ----------------
def noise_attack(y,snr_db,seed):
    rg=np.random.default_rng(seed); p=np.mean(y*y)+1e-15; return y+rg.normal(0,np.sqrt(p/10**(snr_db/10)),len(y))
def local_edit(y,kind,seed):
    rg=np.random.default_rng(seed); z=np.asarray(y,float).copy(); n=len(z); L=max(int(CFG.local_fraction*n),int(.25*CFG.sr)); lo=int(.12*n); hi=max(lo+1,n-L-int(.12*n)); a=int(rg.integers(lo,hi)); b=min(a+L,n)
    if kind=='local_gain': z[a:b]*=.45
    elif kind=='local_noise': z[a:b]=noise_attack(z[a:b],5,seed+1)
    elif kind=='local_filter':
        sos=signal.butter(5,2200,btype='low',fs=CFG.sr,output='sos'); z[a:b]=signal.sosfiltfilt(sos,z[a:b]) if b-a>64 else z[a:b]
    elif kind=='replacement': z[a:b]=rg.normal(0,np.std(z[a:b])+1e-8,b-a)
    elif kind=='copy_move':
        src=max(0,a-L); seg=z[src:src+(b-a)];
        if len(seg)==b-a: z[a:b]=seg
    elif kind=='bandstop':
        sos=signal.butter(4,[900,1600],btype='bandstop',fs=CFG.sr,output='sos'); z[a:b]=signal.sosfiltfilt(sos,z[a:b]) if b-a>64 else z[a:b]
    else: raise ValueError(kind)
    return z,{'start':a,'stop':b,'kind':kind}
TAMPERS=['local_gain','local_noise','local_filter','replacement','copy_move','bandstop']

def center_labels(df,meta):
    centers_samp=df.ti.to_numpy()*CFG.hop
    # Fixed nominal collar for every aspect/method; avoids changing labels during aspect selection.
    half=(max(CFG.scales)/2)*CFG.hop
    return ((centers_samp>=meta['start']-half)&(centers_samp<=meta['stop']+half)).astype(int)
def tf_mask(shape,meta):
    centers=np.arange(shape[1])*CFG.hop; tm=(centers>=meta['start'])&(centers<=meta['stop']); return np.repeat(tm[None,:],shape[0],axis=0)
_EDIT_LP={}
def edited_lp(rec,kind,seed):
    key=(rec['id'],kind,seed)
    if key not in _EDIT_LP:
        y,meta=local_edit(rec['y'],kind,seed); _EDIT_LP[key]=(logpower(y),meta)
    return _EDIT_LP[key]
def benign_transform(y,name,seed):
    rg=np.random.default_rng(seed)
    if name=='identity': return y.copy()
    if name=='gain_mild': return y*rg.uniform(.97,1.03)
    if name=='noise35': return noise_attack(y,35,seed)
    raise ValueError(name)

# ---------------- robust model ----------------
def robust_center_scale(X):
    med=np.nanmedian(X,axis=0); mad=1.4826*np.nanmedian(np.abs(X-med),axis=0); q05,q25,q75,q95=np.nanquantile(X,[.05,.25,.75,.95],axis=0); iqr=(q75-q25)/1.349; c90=(q95-q05)/3.29; sc=np.maximum.reduce([mad,iqr,c90,np.full_like(mad,1e-3)]); return med,sc
def euclid_score(X,med,sc):
    Z=(X-med)/sc; return np.sqrt(np.sum(Z*Z,axis=1))

# ---------------- aspect search ----------------
def dev_aspect_search():
    """Select geometry on development files only using the same covariance-aware score family as the primary detector."""
    rows=[]
    for aspect in CFG.aspect_grid:
        t0=time.time(); null=[]
        for ri,rec in enumerate(SPLIT['development']):
            for ci,ch in enumerate(CFG.null_channels):
                L1=logpower(benign_transform(rec['y'],ch,SEED+200+100*ri+ci))
                d,_=multiscale_features(LP_REF[rec['id']],L1,aspect)
                null.append(model_matrix(d))
        X0=np.vstack(null); med,sc=robust_center_scale(X0); Z0=(X0-med)/sc
        lw=LedoitWolf().fit(Z0); mu=lw.location_; prec=lw.precision_
        def dev_score(X):
            D=(X-med)/sc-mu
            return np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',D,prec,D),0))
        aps=[]
        for ri,rec in enumerate(SPLIT['development']):
            for ti,kind in enumerate(TAMPERS):
                L1,meta=edited_lp(rec,kind,SEED+100*ri+ti)
                d,_=multiscale_features(LP_REF[rec['id']],L1,aspect); y=center_labels(d,meta)
                if len(np.unique(y))>=2:
                    aps.append(average_precision_score(y,dev_score(model_matrix(d))))
        rows.append({'aspect':aspect,'mean_dev_PR_AUC':float(np.mean(aps)),'runtime_sec':time.time()-t0})
        print('aspect',aspect,'PR',rows[-1]['mean_dev_PR_AUC'],'sec',rows[-1]['runtime_sec'],flush=True)
    out=pd.DataFrame(rows); best=float(out.sort_values(['mean_dev_PR_AUC','aspect'],ascending=[False,True]).iloc[0].aspect); return best,out

print('Running aspect selection...',flush=True)
SELECTED_ASPECT,ASPECT_SEARCH=dev_aspect_search(); ASPECT_SEARCH.to_csv(TAB/'development_aspect_search_fixed.csv',index=False); print('SELECTED_ASPECT',SELECTED_ASPECT,flush=True)
GEOM_AUDIT=pd.DataFrame([geometry_audit(s,SELECTED_ASPECT) for s in CFG.scales]); GEOM_AUDIT.to_csv(TAB/'geometry_support_audit.csv',index=False); print(GEOM_AUDIT.to_string(index=False),flush=True)
if os.environ.get('STOP_AFTER_ASPECT')=='1':
    raise SystemExit(0)

# ---------------- calibration model ----------------
print('Calibrating model...',flush=True)
CAL=[]
for ri,rec in enumerate(SPLIT['calibration']):
    for ci,ch in enumerate(CFG.null_channels):
        d,_=multiscale_features(LP_REF[rec['id']],logpower(benign_transform(rec['y'],ch,SEED+1000*ri+ci)),SELECTED_ASPECT); CAL.append(model_matrix(d))
XCAL=np.vstack(CAL); ROB_MED,ROB_SCALE=robust_center_scale(XCAL); ZCAL=(XCAL-ROB_MED)/ROB_SCALE; LW=LedoitWolf().fit(ZCAL); MU=LW.location_; PREC=LW.precision_; COV=LW.covariance_; DIAG_VAR=np.maximum(np.diag(COV),1e-12)
def mahal_score(X):
    D=(X-ROB_MED)/ROB_SCALE-MU; return np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',D,PREC,D),0))
def diagcov_score(X):
    D=(X-ROB_MED)/ROB_SCALE-MU; return np.sqrt(np.sum(D*D/DIAG_VAR,axis=1))
scaling={'n_features':22,'min_final_scale':float(ROB_SCALE.min()),'median_final_scale':float(np.median(ROB_SCALE)),'max_cal_mahal':float(mahal_score(XCAL).max()),'max_cal_diagcov':float(diagcov_score(XCAL).max()),'diag_comparator':'same calibrated mean and diagonal of the same Ledoit-Wolf covariance'}
json.dump(scaling,open(TAB/'scaling_audit_fixed.json','w'),indent=2); print('scaling',scaling,flush=True)

# ---------------- baselines / maps ----------------
def baseline_rows(L0,L1,aspect,size=32):
    T=min(L0.shape[1],L1.shape[1]); D=L1[:,:T]-L0[:,:T]; centers=common_centers(D.shape,(size,),aspect); h,w=aspect_patch_shape(size,aspect); P=extract_batch(D,centers,h,w)
    raw=np.linalg.norm(P.reshape(len(P),-1),axis=1); Zp=resample_batch(P,size,'polar',True); er,ea,ei=structural_energy_batch(Zp); polar=np.sqrt(er+ea+ei)
    Zc=resample_batch(P,size,'cart',True)*disk_mask(size)[None,:,:]; er,ea,ei=structural_energy_batch(Zc); cart=np.sqrt(er+ea+ei)
    df=pd.DataFrame({'fi':centers[:,0],'ti':centers[:,1],'raw':raw,'ellipse_cart_wht':cart,'polar_single':polar}); df['temporal_half_support_frames']=w/2; return df,D.shape

def hann2(shape):
    if isinstance(shape,int): shape=(shape,shape)
    h,w=shape; q=np.outer(np.hanning(h),np.hanning(w)); return q/(q.max()+1e-15)
def score_to_map(shape,rows,scores,support_shape,mode='evidence',tau0=0.0):
    if isinstance(support_shape,int): support_shape=(support_shape,support_shape)
    hh,ww=support_shape; acc=np.zeros(shape); den=np.zeros(shape); den2=np.zeros(shape); wt=hann2((hh,ww))
    for (_,r),s in zip(rows.iterrows(),scores):
        fi,ti=int(r.fi),int(r.ti); i0=fi-hh//2; j0=ti-ww//2; i1=i0+hh; j1=j0+ww
        if mode=='average': acc[i0:i1,j0:j1]+=wt*s; den[i0:i1,j0:j1]+=wt
        elif mode=='evidence': acc[i0:i1,j0:j1]+=wt*s; den2[i0:i1,j0:j1]+=wt*wt
        elif mode=='exceedance': acc[i0:i1,j0:j1]+=wt*max(s-tau0,0); den[i0:i1,j0:j1]+=wt
    out=np.zeros(shape)
    if mode=='evidence': m=den2>CFG.eps_map; out[m]=acc[m]/np.sqrt(den2[m]+CFG.eps_map)
    else: m=den>CFG.eps_map; out[m]=acc[m]/(den[m]+CFG.eps_map)
    return out
def best_threshold(y,s):
    p,r,t=precision_recall_curve(y,s)
    if len(t)==0:return np.inf
    f=2*p[:-1]*r[:-1]/(p[:-1]+r[:-1]+1e-15); return float(t[np.nanargmax(f)])

print('Selecting map mode...',flush=True)
map_rows=[]; map_modes=['average','evidence','exceedance']; mpsr_support=aspect_patch_shape(max(CFG.scales),SELECTED_ASPECT); baseline_support=aspect_patch_shape(32,SELECTED_ASPECT)
for ri,rec in enumerate(SPLIT['development']):
    dn,_=multiscale_features(LP_REF[rec['id']],logpower(noise_attack(rec['y'],35,SEED+ri)),SELECTED_ASPECT); med,sc=robust_center_scale(model_matrix(dn))
    for ti,kind in enumerate(TAMPERS):
        L1,meta=edited_lp(rec,kind,SEED+500+100*ri+ti); d,shape=multiscale_features(LP_REF[rec['id']],L1,SELECTED_ASPECT); scores=euclid_score(model_matrix(d),med,sc); gt=tf_mask(shape,meta)
        for mode in map_modes:
            M=score_to_map(shape,d,scores,mpsr_support,mode,float(np.median(scores)) if mode=='exceedance' else 0); thr=best_threshold(gt.ravel().astype(int),M.ravel()); iou=jaccard_score(gt.ravel().astype(int),(M>=thr).ravel().astype(int),zero_division=0); map_rows.append({'file_id':rec['id'],'kind':kind,'mode':mode,'IoU':iou})
MAP_DEV=pd.DataFrame(map_rows); SELECTED_MAP_MODE=MAP_DEV.groupby('mode').IoU.mean().sort_values(ascending=False).index[0]; MAP_DEV.to_csv(TAB/'development_map_mode_search_fixed.csv',index=False); print('MAP MODE',SELECTED_MAP_MODE,MAP_DEV.groupby('mode').IoU.mean().to_dict(),flush=True)

SCORE_NAMES=['raw','ellipse_cart_wht','polar_single','MPSR_diag','MPSR_mahal']; CAL_PATCH={k:[] for k in SCORE_NAMES}; CAL_PIX={k:[] for k in SCORE_NAMES}
print('Calibrating thresholds...',flush=True)
for ri,rec in enumerate(SPLIT['calibration']):
    for ci,ch in enumerate(CFG.null_channels):
        L1=logpower(benign_transform(rec['y'],ch,SEED+8000+100*ri+ci)); L0=LP_REF[rec['id']]; b,shape=baseline_rows(L0,L1,SELECTED_ASPECT,32); m,_=multiscale_features(L0,L1,SELECTED_ASPECT); X=model_matrix(m)
        local={'raw':(b,b.raw.to_numpy(),baseline_support),'ellipse_cart_wht':(b,b.ellipse_cart_wht.to_numpy(),baseline_support),'polar_single':(b,b.polar_single.to_numpy(),baseline_support),'MPSR_diag':(m,diagcov_score(X),mpsr_support),'MPSR_mahal':(m,mahal_score(X),mpsr_support)}
        for name,(rr,s,supp) in local.items():
            CAL_PATCH[name].append(s); M=score_to_map(shape,rr,s,supp,SELECTED_MAP_MODE,float(np.median(s)) if SELECTED_MAP_MODE=='exceedance' else 0); CAL_PIX[name].append(M.ravel())
PATCH_THRESH={n:float(np.quantile(np.concatenate(CAL_PATCH[n]),CFG.operating_quantile)) for n in SCORE_NAMES}; MAP_THRESH={n:float(np.quantile(np.concatenate(CAL_PIX[n]),CFG.operating_quantile)) for n in SCORE_NAMES}; print('PATCH_THRESH',PATCH_THRESH,flush=True); print('MAP_THRESH',MAP_THRESH,flush=True)

print('Held-out test...',flush=True)
rows=[]
for ri,rec in enumerate(SPLIT['test']):
    print(' test',rec['id'],flush=True)
    for ti,kind in enumerate(TAMPERS):
        L1,meta=edited_lp(rec,kind,SEED+12000+100*ri+ti); L0=LP_REF[rec['id']]; b,shape=baseline_rows(L0,L1,SELECTED_ASPECT,32); m,_=multiscale_features(L0,L1,SELECTED_ASPECT); X=model_matrix(m); gt=tf_mask(shape,meta).astype(int)
        local={'raw':(b,b.raw.to_numpy(),baseline_support),'ellipse_cart_wht':(b,b.ellipse_cart_wht.to_numpy(),baseline_support),'polar_single':(b,b.polar_single.to_numpy(),baseline_support),'MPSR_diag':(m,diagcov_score(X),mpsr_support),'MPSR_mahal':(m,mahal_score(X),mpsr_support)}
        for name,(rr,s,supp) in local.items():
            yl=center_labels(rr,meta)
            if len(np.unique(yl))<2: continue
            roc=roc_auc_score(yl,s); ap=average_precision_score(yl,s); pred=(s>=PATCH_THRESH[name]).astype(int); f1=precision_recall_fscore_support(yl,pred,average='binary',zero_division=0)[2]
            M=score_to_map(shape,rr,s,supp,SELECTED_MAP_MODE,float(np.median(s)) if SELECTED_MAP_MODE=='exceedance' else 0); iou=jaccard_score(gt.ravel(),(M>=MAP_THRESH[name]).ravel().astype(int),zero_division=0)
            rows.append({'file_id':rec['id'],'kind':kind,'representation':name,'ROC_AUC':roc,'PR_AUC':ap,'F1':f1,'TS_IoU':iou})
TEST=pd.DataFrame(rows); TEST.to_csv(TAB/'heldout_tamper_results_fixed.csv',index=False); SUMMARY=TEST.groupby('representation')[['ROC_AUC','PR_AUC','F1','TS_IoU']].mean().sort_values('PR_AUC',ascending=False); SUMMARY.to_csv(TAB/'paper_results_main_fixed.csv'); print('\nSUMMARY\n',SUMMARY,flush=True)
BYEDIT=TEST.groupby(['kind','representation'])[['PR_AUC','F1','TS_IoU']].mean().reset_index(); BYEDIT.to_csv(TAB/'paper_results_by_edit_all_fixed.csv',index=False); p=BYEDIT[BYEDIT.representation=='MPSR_mahal'].merge(BYEDIT[BYEDIT.representation=='raw'],on='kind',suffixes=('_MPSR','_Raw')); p.to_csv(TAB/'paper_results_by_edit_fixed.csv',index=False); print('\nBY EDIT\n',p.to_string(index=False),flush=True)
FILE=TEST.groupby(['file_id','representation'])[['ROC_AUC','PR_AUC','F1','TS_IoU']].mean().reset_index(); FILE.to_csv(TAB/'file_level_mean_fixed.csv',index=False)
pair=[]
for base in ['raw','ellipse_cart_wht','polar_single','MPSR_diag']:
    A=FILE[FILE.representation=='MPSR_mahal']; B=FILE[FILE.representation==base]; M=A.merge(B,on='file_id',suffixes=('_p','_b'))
    for metric in ['ROC_AUC','PR_AUC','F1','TS_IoU']:
        d=M[f'{metric}_p']-M[f'{metric}_b']; pair.append({'baseline':base,'metric':metric,'mean_gain':float(d.mean()),'min_gain':float(d.min()),'positive_files':int((d>0).sum()),'n_files':len(d),'sign_p_one_sided':float(.5**len(d)) if np.all(d>0) else np.nan})
PAIR=pd.DataFrame(pair); PAIR.to_csv(TAB/'paired_file_differences_fixed.csv',index=False); print('\nPAIRS\n',PAIR.to_string(index=False),flush=True)

# ---------------- QIM audit ----------------
def qim_embed(c,b,delta):
    k=np.round((c/delta-b)/2.0); return delta*(2*k+b)
def family_candidate(C,q):
    ii,jj=np.indices(C.shape)
    if q=='radial': mask=(ii>0)&(jj==0)
    elif q=='angular': mask=(ii==0)&(jj>0)
    else: mask=(ii>0)&(jj>0)
    idx=np.argwhere(mask); vals=np.abs(C[idx[:,0],idx[:,1]]); a=idx[np.argsort(vals)[len(vals)//2]]; return int(a[0]),int(a[1])
def fwht2_single(X): return fwht2_batch(X[None])[0]
def ifwht2_single(C): return fwht2_single(C)
print('QIM audit...',flush=True)
rho=[]
for rec in SPLIT['calibration']:
    L=LP_REF[rec['id']]; centers=common_centers(L.shape,(32,),SELECTED_ASPECT)[:80]; h,w=aspect_patch_shape(32,SELECTED_ASPECT); Ps=extract_batch(L,centers,h,w)
    for P in Ps:
        Z=resample_batch(P[None],32,'polar',True)[0]; C=fwht2_single(Z); SR=polar_roundtrip(P,32); eres=np.linalg.norm(SR-P)
        for fam in ['radial','angular','interaction']:
            m,n=family_candidate(C,fam); Ct=C.copy(); Ct[m,n]=qim_embed(Ct[m,n],1,CFG.qim_delta); Pq,inside=inverse_polar(ifwht2_single(Ct),P.shape,True,1); Pq=np.where(inside,Pq,P); eemb=np.linalg.norm(Pq-SR); rho.append({'file_id':rec['id'],'family':fam,'rho':eres/(eemb+CFG.eps_energy),'resampling_norm':eres,'embedding_norm':eemb})
RHO=pd.DataFrame(rho); RHO.to_csv(TAB/'qim_geometry_to_embedding_ratio_fixed.csv',index=False); QSUM=RHO.groupby('family').rho.agg(rho_median='median',rho_p90=lambda x:np.quantile(x,.9),rho_max='max').reset_index(); QSUM.to_csv(TAB/'paper_qim_summary_fixed.csv',index=False); print('\nQIM\n',QSUM.to_string(index=False),flush=True)

# equivalence control
rec=SPLIT['test'][0]; L1,meta=edited_lp(rec,'local_noise',SEED+999); D=L1-LP_REF[rec['id']]; centers=common_centers(D.shape,(32,),SELECTED_ASPECT)[:30]; h,w=aspect_patch_shape(32,SELECTED_ASPECT); Z=resample_batch(extract_batch(D,centers,h,w),32,'polar',True); a=wht_structural_energy_batch(Z); b=direct_energy_batch(Z); rel=[float(np.max(np.abs(aa-bb)/(np.abs(bb)+1e-15))) for aa,bb in zip(a,b)]; json.dump({'max_relative_differences_rad_ang_int':rel},open(TAB/'wht_anova_equivalence_fixed.json','w'),indent=2); print('WHT/ANOVA max rel',rel,flush=True)

# figures
order=['MPSR_mahal','MPSR_diag','ellipse_cart_wht','polar_single','raw']; plot=SUMMARY.reindex(order); ax=plot[['PR_AUC','F1','TS_IoU']].plot(kind='bar',figsize=(7,4)); ax.set_ylabel('Metric'); ax.set_title('Frozen mechanistic results - corrected geometry/scoring'); plt.tight_layout(); plt.savefig(FIG/'performance_summary_fixed.png',dpi=220); plt.close()
pv=BYEDIT.pivot(index='kind',columns='representation',values='PR_AUC').reindex(columns=order); ax=pv.plot(kind='bar',figsize=(8,4)); ax.set_ylabel('PR-AUC'); ax.set_title('PR-AUC by synthetic edit family'); plt.tight_layout(); plt.savefig(FIG/'pr_auc_by_edit_fixed.png',dpi=220); plt.close()
pv=BYEDIT.pivot(index='kind',columns='representation',values='TS_IoU').reindex(columns=order); ax=pv.plot(kind='bar',figsize=(8,4)); ax.set_ylabel('TS-IoU'); ax.set_title('Temporal-support IoU by synthetic edit family'); plt.tight_layout(); plt.savefig(FIG/'iou_by_edit_fixed.png',dpi=220); plt.close()
for fam,g in RHO.groupby('family'): plt.hist(np.log10(g.rho.to_numpy()+1e-15),bins=30,alpha=.45,label=fam)
plt.xlabel('log10 rho'); plt.ylabel('Count'); plt.title('Geometry-to-embedding ratio'); plt.legend(); plt.tight_layout(); plt.savefig(FIG/'qim_rho_distribution_fixed.png',dpi=220); plt.close()

ENV={'python':platform.python_version(),'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'librosa':librosa.__version__,'seed':SEED,'selected_aspect':SELECTED_ASPECT,'selected_map_mode':SELECTED_MAP_MODE,'aspect_support_definition':'H=even_round(s/sqrt(a)), W=even_round(s*sqrt(a)); time=columns','largest_support_H_W':list(mpsr_support),'largest_temporal_half_support_sec':mpsr_support[1]/2*CFG.hop/CFG.sr}
json.dump(ENV,open(MAN/'environment_and_frozen_parameters.json','w'),indent=2); print('\nENV\n',json.dumps(ENV,indent=2),flush=True); print('DONE',ROOT,flush=True)

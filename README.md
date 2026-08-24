# Multiscale Geometry-Normalized Polar–Walsh Structural Residuals for Reference-Assisted Audio Integrity

Reproducibility code and frozen synthetic results for the manuscript by **Sergo A. Episkoposian** and **Svetlana A. Grigoryan**.

This repository contains **code and numerical/figure outputs only**. The manuscript itself is intentionally not included.

## What this repository verifies

- aspect-aware polar geometry with zero boundary-clamped polar samples;
- development-only aspect-ratio selection over `{0.50, 0.75, 1.00, 1.50, 2.00}`;
- exact WHT/direct-ANOVA structural-energy equivalence up to floating-point precision;
- the corrected 22-dimensional multiscale structural representation;
- matched diagonal-covariance versus full Ledoit–Wolf Mahalanobis scoring;
- frozen synthetic held-out results reported in the paper;
- edit-specific PR-AUC, F1, and temporal-support IoU summaries;
- the negative QIM geometry-to-embedding audit;
- independent-file paired differences and the exact `n=4` sign-test limitation.

## Main frozen result

The corrected frozen synthetic evaluation reports for **MPSR Mahalanobis**:

| Metric | Value |
|---|---:|
| ROC-AUC | 0.953 |
| PR-AUC | 0.933 |
| F1 | 0.636 |
| Temporal-support IoU | 0.300 |

The development-only search selects aspect ratio **0.75**. With only four independent held-out files, the one-sided exact sign-test value for four positive paired differences is `0.0625`; the experiment is therefore mechanistic/descriptive rather than population-level evidence.

## Quick start

```bash
python -m pip install -r requirements.txt
python src/reproduce_paper.py
```

The standalone script regenerates the frozen tables/audits and writes outputs beneath `results/`.

For notebook use, open:

- `notebooks/paper_reproduction.ipynb` — paper reproduction workflow;
- `notebooks/real_audio_validation_protocol.ipynb` — separate protocol for future validation on external speech, music, and environmental recordings.

## Repository structure

- `src/reproduce_paper.py` — standalone reproduction script.
- `notebooks/` — reproduction and real-audio validation notebooks.
- `results/` — frozen numerical results, audits, environment metadata, and figures.
- `docs/REPRODUCIBILITY_NOTES.txt` — scope and reproducibility notes.
- `requirements.txt` — Python dependencies.

## Scope

The bundled experiment uses synthetic audio and is designed to validate the mechanics of the proposed framework. It is **not** evidence of practical generalization to real-world audio corpora. The real-audio notebook is supplied as a protocol and requires external audio data that are not distributed here.

## Citation

If you use this code, please cite the associated manuscript and the archived software release. The Zenodo DOI will be added to this README and `CITATION.cff` after the first archive is published.

## License

Code in this repository is released under the MIT License. See `LICENSE`.

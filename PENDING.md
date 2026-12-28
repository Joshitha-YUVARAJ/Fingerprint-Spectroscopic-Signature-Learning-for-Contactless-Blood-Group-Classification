# Status: Fingerprint Spectroscopic Signature Learning

**Status as of 12 Oct 2026, 13:46: both papers are complete.** There are no red TBD values,
no placeholder figures and no "[Revise ...]" notes left.

| Paper | File | Pages |
|---|---|---|
| IEEE conference | `IEEE_Paper/main.pdf` (source `main.tex`) | 7 |
| Springer LNCS | `Springer_Paper/main.pdf` (source `main.tex`) | 17 (incl. references) |

## Final results (test set, n = 899, 2-epoch schedule for deep models)

| Method | Acc. % | Macro-F1 % | AUC |
|---|---|---|---|
| Logistic Regression on spectroscopic signature | 78.64 | 78.82 | 0.974 |
| SVM-RBF on signature | 77.09 | 77.44 | 0.973 |
| SVM-RBF on raw pixels (PCA-100) | 52.61 | 52.59 | 0.888 |
| ResNet-18 | 78.53 | 78.81 | – |
| MobileNetV3-Small (did not converge in 2 epochs) | 16.80 | 3.60 | 0.795 |
| Spatial branch only (SE-ResNet) | 78.75 | 79.33 | 0.971 |
| Spectral branch only | 64.07 | 63.25 | 0.948 |
| **FSSL-Net (proposed)** | **77.53** | **77.74** | **0.976** |

**Ablation (macro-F1 %):**
- full 77.74
- fixed Gabor 74.78 (the largest drop, so the learnable Gabor bank matters)
- concat fusion 78.65
- no SupCon 77.93

**ABO / Rh** (marginalised from the 8-class posterior):
- ABO: 80.09 % accuracy
- Rh: 89.10 % accuracy (AUC 0.968)

**Contactless robustness** (accuracy at severity 0 → 1 → 2 → 3 → 4):
- FSSL-Net: 77.5 → 75.5 → 73.3 → 52.0 → 31.3
- Spatial-only: 78.8 → 70.5 → 70.9 → 58.8 → 31.8
- FSSL-Net is more robust at mild and moderate severity (1–2).

**Statistics:**
- Permutation test: p = 0.001
- McNemar test, FSSL-Net vs spatial-only: p = 0.434 (not significant)

## Honest notes (already written into both papers)

- The deep models were trained for **2 epochs only**, because the deadline left no time for
  more. The papers state this in *Implementation Details* and as threat (vi).
  FSSL-Net is on par with the strongest baseline. It is **not** significantly better.
- Label provenance (`cluster_0`–`cluster_7` file names), 4 label-conflicting duplicates,
  orientation-dominated features and attention on borders all point to acquisition bias.
  These points are discussed in *Threats to Validity*.

## Optional improvements (not required for a complete paper)

1. Longer training gives stronger deep-model numbers. On a free Kaggle or Colab GPU (about 2–3 h):
   `python run_all.py --out outputs/main --epochs 30 --retrain --stages train evaluate figures latex`
   Then change "2 epochs" to "30 epochs" in both `main.tex` files (2 places each), and
   re-check the result sentences in Results.
2. Check the page limit of the target venue (IEEE currently 7 pages).
3. Add ORCID iDs to the Springer `\author{}` block if the venue requires them.
4. Compile on Overleaf with pdfLaTeX for the final Times font.

# Fingerprint Spectroscopic Signature Learning for Contactless Blood Group Classification

Joshitha Y, Dr. Karthi Govindaraju. Department of Artificial Intelligence and Machine Learning, Saveetha Engineering College, Chennai, India.

```
.
├── code/              Python implementation (FSSL-Net), experiment pipeline, tests
│   ├── run_all.py     one command runs every experiment and refreshes both papers
│   ├── src/fssl/      library: preprocessing, contactless simulator, spectral signature,
│   │                  models, training, baselines, metrics, figures, LaTeX export
│   ├── tests/         unit tests (pytest)
│   ├── data/          dataset_blood_group/<A+|A-|AB+|AB-|B+|B-|O+|O->/*.BMP
│   └── outputs/main/  checkpoints, results.json, logs, figures
├── IEEE_Paper/        IEEEtran conference manuscript (main.tex, references.bib)
└── Springer_Paper/    Springer LNCS manuscript (main.tex, references.bib)
```

Both paper folders have a `generated/` subfolder (LaTeX macros and table rows) and a
`figures/` subfolder. `run_all.py` writes both of these, so every number in the manuscripts
comes from the latest experiment run. Nothing in those folders is typed by hand.

## 1. Setup

```bash
cd code
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # or /whl/cpu
pip install -r requirements.txt
```

## 2. Dataset

The experiments use the public 6,000-image fingerprint blood-group dataset
(8 classes, BMP, 96x103 px). It was obtained from the CC0 Kaggle redistribution
<https://www.kaggle.com/datasets/shriyaapatkar/fingerprint-and-blood-group-dataset>
and extracted to `code/data/dataset_blood_group/`.

Anonymous download (no Kaggle account needed at the time of writing):

```bash
curl -L -o fp.zip https://www.kaggle.com/api/v1/datasets/download/shriyaapatkar/fingerprint-and-blood-group-dataset
python -c "import zipfile; zipfile.ZipFile('fp.zip').extractall('code/data')"
```

## 3. Run

```bash
cd code
python -m pytest -q tests          # unit tests
python run_all.py --quick --out outputs/smoke --no-export   # 2-epoch smoke test
python run_all.py                  # full study (approx. 2-3 h on a laptop GPU)
python run_all.py --stages figures latex                    # re-render figures/tables only
```

Pipeline stages:

1. `prepare`: preprocessing and caching. The split is duplicate-aware, so images that share a perceptual hash never cross train/val/test.
2. `baselines`: the spectroscopic signature with SVM, RF, k-NN and LR classifiers, plus a PCA-pixel SVM and a label-permutation test.
3. `train`: FSSL-Net, ResNet-18, MobileNetV3-Small, and the ablation variants.
4. `evaluate`: test metrics with bootstrap 95% CIs, ABO/Rh marginals, McNemar tests, and contactless-robustness sweeps (severity 0-4).
5. `figures`: vector PDF figures.
6. `latex`: writes `generated/*.tex` into both paper folders and copies the figures.

## 4. Red placeholders (TBD) in the papers

The papers already contain real results for the dataset statistics, all classical
baselines, the signature feature-group analysis and the 1,000-permutation test
(`code/outputs/main`). Everything that needs the deep models is shown in **red**:
`TBD` for numbers, red boxes for figures, and red sentences such as
`[Revise after training: ...]`. To fill them in:

```bash
cd code
python run_all.py --out outputs/main --stages train evaluate figures latex
```

This fills every number, table and figure automatically. Then rewrite the few red
`\pending{...}` sentences by hand, because they interpret the results.

## 5. Compile the papers

Upload a paper folder to Overleaf, or compile it locally:

```bash
cd IEEE_Paper     && pdflatex main && bibtex main && pdflatex main && pdflatex main
cd Springer_Paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`IEEEtran.cls`, `llncs.cls` and `splncs04.bst` come with TeX Live and Overleaf.

## 6. Scientific caveats (stated in both papers)

* In the dataset, every class folder corresponds exactly to one file-name prefix
  (`cluster_0` to `cluster_7`). This suggests the labels may come from a clustering
  step and not from serological typing. The models never see file names, but the
  provenance of the labels cannot be checked independently.
* The images are contact-sensor impressions. Contactless conditions are **simulated**
  (finger curvature, defocus, low contrast, illumination, noise, JPEG). No real
  contactless captures were used.
* The biological link between dermatoglyphics and ABO/Rh blood group is contested.
  The system is a research prototype. It is not a substitute for serological blood typing.

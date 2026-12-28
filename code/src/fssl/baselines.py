"""Classical baselines on the hand-crafted spectroscopic signature and on raw pixels,
plus a label-permutation test that checks the signal is not a statistical artefact."""
from __future__ import annotations

import time

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .spectral import SpectralSignature


@torch.no_grad()
def extract_signatures(images: np.ndarray, cfg, batch_size: int = 256, device: str = "cpu") -> np.ndarray:
    sig = SpectralSignature(cfg.img_size, cfg.n_radial, cfg.n_angular, cfg.gabor_wavelengths,
                            cfg.gabor_orientations, cfg.gabor_ksize, cfg.wavelet_levels,
                            learnable_gabor=False).to(device).eval()
    out = []
    for i in range(0, len(images), batch_size):
        x = torch.from_numpy(images[i:i + batch_size].astype(np.float32) / 127.5 - 1.0)[:, None].to(device)
        out.append(sig(x)["vector"].cpu().numpy())
    return np.concatenate(out)


def _models(seed: int) -> dict:
    return {
        "svm_sig": ("SVM-RBF (spectroscopic signature)",
                    make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=seed)),
                    {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 0.01]}),
        "rf_sig": ("Random Forest (spectroscopic signature)",
                   RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=seed),
                   {"max_depth": [None, 20]}),
        "knn_sig": ("k-NN (spectroscopic signature)",
                    make_pipeline(StandardScaler(), KNeighborsClassifier()),
                    {"kneighborsclassifier__n_neighbors": [5, 11, 21]}),
        "lr_sig": ("Logistic Regression (spectroscopic signature)",
                   make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
                   {"logisticregression__C": [0.1, 1, 10]}),
    }


def run_classical(feats: np.ndarray, labels: np.ndarray, images: np.ndarray, splits: dict, seed: int, log=print) -> dict:
    tr, va, te = splits["train"], splits["val"], splits["test"]
    trva = np.concatenate([tr, va])
    ps = PredefinedSplit(np.r_[np.full(len(tr), -1), np.zeros(len(va))])
    results = {}
    specs = _models(seed)
    raw = images.reshape(len(images), -1).astype(np.float32) / 255.0
    specs["svm_pix"] = ("SVM-RBF (PCA-100 raw pixels)",
                        make_pipeline(StandardScaler(), PCA(100, random_state=seed),
                                      SVC(kernel="rbf", probability=True, random_state=seed)),
                        {"svc__C": [1, 10, 100]})
    for key, (label, est, grid) in specs.items():
        X = raw if key.endswith("_pix") else feats
        t0 = time.time()
        gs = GridSearchCV(est, grid, cv=ps, scoring="f1_macro", n_jobs=1, refit=False).fit(X[trva], labels[trva])
        best = est.set_params(**gs.best_params_).fit(X[tr], labels[tr])
        prob = best.predict_proba(X[te])
        results[key] = dict(label=label, prob=prob, best_params=gs.best_params_, time_s=time.time() - t0)
        log(f"[baseline] {label}: params {gs.best_params_}, test acc {(prob.argmax(1) == labels[te]).mean():.4f}")
    return results


def signature_groups(cfg) -> dict:
    """Column slices of the signature vector, in the order built by SpectralSignature."""
    r, a, s = cfg.n_radial, cfg.n_angular, SpectralSignature.N_SCALARS
    g = 2 * len(cfg.gabor_wavelengths) * cfg.gabor_orientations
    w = 3 * cfg.wavelet_levels + 1
    edges = np.cumsum([0, r, a, s, g, w])
    names = ["Radial spectrum", "Angular spectrum", "Spectral descriptors", "Gabor energies", "Wavelet energies"]
    return {n: np.arange(edges[i], edges[i + 1]) for i, n in enumerate(names)}


def group_ablation(feats, labels, splits, cfg, log=print) -> dict:
    """Which parts of the spectroscopic signature carry the class information?"""
    from sklearn.metrics import f1_score
    tr, te = splits["train"], splits["test"]
    groups = signature_groups(cfg)
    rotation_invariant = np.concatenate([v for k, v in groups.items() if k != "Angular spectrum"])
    sets = {**{k: v for k, v in groups.items()}, "All except angular": rotation_invariant,
            "Full signature": np.arange(feats.shape[1])}
    out = {}
    for name, cols in sets.items():
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)).fit(feats[tr][:, cols], labels[tr])
        pred = m.predict(feats[te][:, cols])
        out[name] = dict(dim=int(len(cols)), accuracy=float((pred == labels[te]).mean()),
                         f1=float(f1_score(labels[te], pred, average="macro")))
        log(f"[sig-groups] {name:22s} dim {len(cols):3d} acc {out[name]['accuracy']:.4f}")
    return out


def permutation_test(feats, labels, splits, n_perm: int = 100, seed: int = 0, log=print) -> dict:
    """Train a linear classifier (shrinkage LDA) on the signature with true vs shuffled
    training labels [Ojala & Garriga, 2010]."""
    from joblib import Parallel, delayed
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    tr, te = splits["train"], splits["test"]
    model = lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    acc = lambda y_tr: float((model().fit(feats[tr], y_tr).predict(feats[te]) == labels[te]).mean())
    true_acc = acc(labels[tr])
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(labels[tr]) for _ in range(n_perm)]
    null = np.array(Parallel(n_jobs=-1)(delayed(acc)(yp) for yp in perms))
    p = (1 + (null >= true_acc).sum()) / (n_perm + 1)
    log(f"[permutation] true acc {true_acc:.4f}, null {null.mean():.4f}+-{null.std():.4f}, p={p:.4g}")
    return dict(true_acc=true_acc, null_mean=float(null.mean()), null_std=float(null.std()),
                null_max=float(null.max()), p_value=float(p), n_perm=n_perm, null=null.tolist())

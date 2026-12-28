"""Metrics, confidence intervals, statistical tests and ABO / Rh marginalisation."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)

from . import ABO_GROUPS, CLASSES, RH_GROUPS


def core_metrics(y: np.ndarray, prob: np.ndarray) -> dict:
    pred = prob.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    m = dict(accuracy=accuracy_score(y, pred), precision=p, recall=r, f1=f,
             kappa=cohen_kappa_score(y, pred), mcc=matthews_corrcoef(y, pred))
    try:
        m["auc"] = roc_auc_score(y, prob, multi_class="ovr", average="macro", labels=list(range(prob.shape[1])))
    except ValueError:
        m["auc"] = float("nan")
    return {k: float(v) for k, v in m.items()}


def bootstrap_ci(y, prob, n: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    rng = np.random.default_rng(seed)
    pred = prob.argmax(1)
    acc, f1 = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        acc.append(accuracy_score(y[i], pred[i]))
        f1.append(f1_score(y[i], pred[i], average="macro", zero_division=0))
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return dict(accuracy_ci=np.percentile(acc, q).tolist(), f1_ci=np.percentile(f1, q).tolist())


def per_class(y, prob) -> list[dict]:
    pred = prob.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(len(CLASSES)), zero_division=0)
    out = []
    for k, c in enumerate(CLASSES):
        tn = ((y != k) & (pred != k)).sum()
        fp = ((y != k) & (pred == k)).sum()
        spec = tn / max(tn + fp, 1)
        try:
            auc = roc_auc_score((y == k).astype(int), prob[:, k])
        except ValueError:
            auc = float("nan")
        out.append(dict(cls=c, precision=float(p[k]), recall=float(r[k]), specificity=float(spec),
                        f1=float(f[k]), auc=float(auc), support=int(s[k])))
    return out


def marginal(y, prob, kind: str) -> dict:
    """Collapse the 8-way posterior into ABO (4-way) or Rh (2-way) posteriors."""
    groups = ABO_GROUPS if kind == "abo" else RH_GROUPS
    key = (lambda c: c[:-1]) if kind == "abo" else (lambda c: c[-1])
    M = np.zeros((len(CLASSES), len(groups)))
    for i, c in enumerate(CLASSES):
        M[i, groups.index(key(c))] = 1
    yg = M[y].argmax(1)
    pg = prob @ M
    m = core_metrics(yg, pg)
    if len(groups) == 2:
        m["auc"] = float(roc_auc_score(yg, pg[:, 1]))
    return m


def mcnemar(y, pred_a, pred_b) -> dict:
    a_ok, b_ok = pred_a == y, pred_b == y
    n01, n10 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return dict(n01=n01, n10=n10, p=float(p))


def full_report(y, prob, n_boot: int = 1000) -> dict:
    return dict(metrics=core_metrics(y, prob), ci=bootstrap_ci(y, prob, n_boot), per_class=per_class(y, prob),
                abo=marginal(y, prob, "abo"), rh=marginal(y, prob, "rh"),
                confusion=confusion_matrix(y, prob.argmax(1), labels=range(len(CLASSES))).tolist())

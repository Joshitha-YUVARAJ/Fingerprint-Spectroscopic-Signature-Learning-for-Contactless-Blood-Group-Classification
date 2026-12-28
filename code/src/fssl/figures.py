"""Publication figures (vector PDF + PNG preview)."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from . import CLASSES  # noqa: E402

# Validated categorical palette (fixed order) and single-hue sequential ramp.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])

SINGLE, DOUBLE = 3.45, 7.0

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- architecture
def architecture(out: Path):
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#f3f2ee", ec=INK2, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                    fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.6,
                fontweight="bold" if bold else "normal", color=INK, linespacing=1.15)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK2))

    blue, orange, aqua = "#cde2fb", "#fbdccf", "#cdeee1"
    box(0.5, 13, 9.5, 10, "Contact /\ncontactless\nfinger\ncapture")
    box(12.5, 13, 11, 10, "Preprocessing\nROI segment.\nCLAHE\nridge norm.")
    arrow(10.3, 18, 12.2, 18)
    # spatial branch
    box(27, 25, 17, 9, "Spatial branch\nSE-ResNet encoder\n$F\\in\\mathbb{R}^{256\\times8\\times8}$", fc=blue)
    # spectral branch
    box(27, 2, 17, 13, "Spectroscopic signature\nPolar spectrum $P(r,\\theta)$\nlearnable Gabor bank\nHaar wavelet energies\nspectral descriptors", fc=orange)
    box(47, 2, 14, 13, "Spectral encoder\npolar-CNN $\\|$\nsignature MLP\n$\\mathbf{s}\\in\\mathbb{R}^{256}$", fc=orange)
    arrow(23.8, 20, 26.7, 29)
    arrow(23.8, 16, 26.7, 9)
    arrow(44.3, 8.5, 46.7, 8.5)
    # fusion
    box(64, 12, 15, 14, "Spectral-guided\ncross-attention\n$Q{=}\\mathbf{s}$, $K,V{=}F$\n+ gated fusion", fc=aqua, bold=False)
    arrow(44.3, 29.5, 63.7, 22)
    arrow(61.3, 8.5, 63.7, 15)
    box(82, 21, 17, 8, "Classifier\n8 groups (A$\\pm$, B$\\pm$,\nAB$\\pm$, O$\\pm$)", fc="#e6e5e0")
    box(82, 8, 17, 8, "Projection head\nSupCon loss", fc="#e6e5e0")
    arrow(79.3, 21, 81.7, 24)
    arrow(79.3, 17, 81.7, 12)
    ax.text(90.5, 4.5, "ABO / Rh posteriors by\nmarginalisation", ha="center", va="center", fontsize=6, color=INK2)
    _save(fig, out, "fig_architecture")


# ----------------------------------------------------------------------------- data figures
def samples(raw_by_class: dict, prep_by_class: dict, out: Path):
    fig, axes = plt.subplots(3, 8, figsize=(DOUBLE, 2.9))
    for j, c in enumerate(CLASSES):
        r, p = raw_by_class[c], prep_by_class[c]
        x = p.astype(np.float32) - p.mean()
        w = np.outer(np.hanning(x.shape[0]), np.hanning(x.shape[1]))
        spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(x * w))) ** 2)
        for i, (im, cm) in enumerate([(r, "gray"), (p, "gray"), (spec, "magma")]):
            axes[i, j].imshow(im, cmap=cm)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            axes[i, j].grid(False)
            for s in axes[i, j].spines.values():
                s.set_visible(False)
        axes[0, j].set_title(c, fontsize=8)
    for i, t in enumerate(["Raw", "Pre-\nprocessed", "Log power\nspectrum"]):
        axes[i, 0].set_ylabel(t, fontsize=7)
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    _save(fig, out, "fig_samples")


def contactless_examples(raw: np.ndarray, levels: list, out: Path, prep_fn=None):
    from .contactless import simulate
    fig, axes = plt.subplots(1 if prep_fn is None else 2, len(levels), figsize=(DOUBLE * 0.75, 1.0 if prep_fn is None else 2.0))
    axes = np.atleast_2d(axes)
    rng = np.random.default_rng(3)
    for j, s in enumerate(levels):
        im = simulate(raw, s, rng)
        rows = [im] + ([prep_fn(im)] if prep_fn else [])
        for i, r in enumerate(rows):
            a = axes[i, j]
            a.imshow(r, cmap="gray")
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
            for sp in a.spines.values():
                sp.set_visible(False)
        axes[0, j].set_title(f"severity {s}", fontsize=7)
    if prep_fn:
        axes[0, 0].set_ylabel("simulated", fontsize=7)
        axes[1, 0].set_ylabel("preprocessed", fontsize=7)
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    _save(fig, out, "fig_contactless")


def class_signatures(feats: np.ndarray, labels: np.ndarray, n_radial: int, n_angular: int, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.0))
    r = np.linspace(1.5 / 128, 0.5, n_radial)
    th = np.arange(n_angular) * 180 / n_angular
    for k, c in enumerate(CLASSES):
        m = feats[labels == k]
        if not len(m):
            continue
        axes[0].plot(r, m[:, :n_radial].mean(0), color=SERIES[k], lw=1.2, label=c)
        axes[1].plot(th, m[:, n_radial:n_radial + n_angular].mean(0), color=SERIES[k], lw=1.2, label=c)
    axes[0].set_xlabel("Spatial frequency $r$ (cycles/pixel)")
    axes[0].set_ylabel("Mean log power")
    axes[0].set_title("(a) Radial (ridge-frequency) spectrum")
    axes[1].set_xlabel(r"Orientation $\theta$ (degrees)")
    axes[1].set_title("(b) Angular (orientation) spectrum")
    axes[1].legend(ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5))
    _save(fig, out, "fig_signatures")


# ----------------------------------------------------------------------------- result figures
def curves(history: list, out: Path):
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(SINGLE, 1.5))
    axes[0].plot(ep, [h["train_loss"] for h in history], color=SERIES[0], label="train")
    axes[0].plot(ep, [h["val_loss"] for h in history], color=SERIES[1], label="validation")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[1].plot(ep, [h["train_acc"] for h in history], color=SERIES[0], label="train")
    axes[1].plot(ep, [h["val_acc"] for h in history], color=SERIES[1], label="validation")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend(loc="lower right")
    fig.tight_layout(w_pad=1.0)
    _save(fig, out, "fig_curves")


def confusion(cm: np.ndarray, out: Path, name: str = "fig_confusion"):
    cm = np.asarray(cm, float)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(SINGLE, SINGLE * 0.9))
    ax.imshow(cmn, cmap=SEQ, vmin=0, vmax=1)
    ax.grid(False)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            v = cmn[i, j]
            ax.text(j, i, f"{v:.2f}" if v >= 0.005 else "", ha="center", va="center", fontsize=6,
                    color="#ffffff" if v > 0.55 else INK)
    ax.set_xticks(range(8), CLASSES)
    ax.set_yticks(range(8), CLASSES)
    ax.set_xlabel("Predicted blood group")
    ax.set_ylabel("True blood group")
    for s in ax.spines.values():
        s.set_visible(False)
    _save(fig, out, name)


def roc(y: np.ndarray, prob: np.ndarray, out: Path):
    from sklearn.metrics import auc, roc_curve
    fig, ax = plt.subplots(figsize=(SINGLE, SINGLE * 0.8))
    for k, c in enumerate(CLASSES):
        if (y == k).sum() == 0:
            continue
        fpr, tpr, _ = roc_curve((y == k).astype(int), prob[:, k])
        ax.plot(fpr, tpr, color=SERIES[k], lw=1.2, label=f"{c} (AUC {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color=INK2)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right", fontsize=6)
    _save(fig, out, "fig_roc")


def robustness(rob: dict, labels: dict, out: Path):
    fig, ax = plt.subplots(figsize=(SINGLE, 1.9))
    for i, (k, accs) in enumerate(rob.items()):
        lv = sorted(int(s) for s in accs)
        ax.plot(lv, [accs[str(s)]["accuracy"] for s in lv], color=SERIES[i], marker=MARKERS[i], ms=4,
                label=labels[k])
    ax.set_xlabel("Contactless simulation severity")
    ax.set_ylabel("Test accuracy")
    ax.set_xticks(lv)
    ax.legend(loc="lower left")
    _save(fig, out, "fig_robustness")


def ablation(rows: list, out: Path):
    """rows: list of (label, f1, is_proposed)"""
    fig, ax = plt.subplots(figsize=(SINGLE, 0.32 * len(rows) + 0.4))
    labels = [r[0] for r in rows][::-1]
    vals = [r[1] for r in rows][::-1]
    cols = [SERIES[0] if r[2] else "#9ec5f4" for r in rows][::-1]
    ax.barh(range(len(rows)), vals, color=cols, height=0.6, edgecolor="white", linewidth=1)
    for i, v in enumerate(vals):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(range(len(rows)), labels)
    ax.set_xlabel("Test macro-F1")
    ax.set_xlim(max(0, min(vals) - 0.1), min(1.0, max(vals) + 0.08))
    ax.grid(axis="y", visible=False)
    _save(fig, out, "fig_ablation")


def tsne(emb: np.ndarray, y: np.ndarray, out: Path, seed: int = 0):
    from sklearn.manifold import TSNE
    z = TSNE(2, perplexity=30, init="pca", random_state=seed).fit_transform(emb)
    fig, ax = plt.subplots(figsize=(SINGLE, SINGLE * 0.85))
    for k, c in enumerate(CLASSES):
        m = y == k
        ax.scatter(z[m, 0], z[m, 1], s=7, color=SERIES[k], marker=MARKERS[k], label=c, linewidths=0.2,
                   edgecolors="white", alpha=0.9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.02), markerscale=1.6, handletextpad=0.2)
    _save(fig, out, "fig_tsne")


def attention_maps(images: list, maps: list, titles: list, out: Path):
    fig, axes = plt.subplots(2, len(images), figsize=(DOUBLE, 2.0))
    for j, (im, m, t) in enumerate(zip(images, maps, titles)):
        h = cv2.resize(m.astype(np.float32), im.shape[::-1], interpolation=cv2.INTER_CUBIC)
        h = (h - h.min()) / (h.max() - h.min() + 1e-8)
        axes[0, j].imshow(im, cmap="gray")
        axes[1, j].imshow(im, cmap="gray")
        axes[1, j].imshow(h, cmap=SEQ, alpha=0.55)
        axes[0, j].set_title(t, fontsize=7)
        for a in axes[:, j]:
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
            for s in a.spines.values():
                s.set_visible(False)
    axes[0, 0].set_ylabel("input", fontsize=7)
    axes[1, 0].set_ylabel("attention", fontsize=7)
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    _save(fig, out, "fig_attention")


def permutation(perm: dict, out: Path):
    fig, ax = plt.subplots(figsize=(SINGLE, 1.6))
    ax.hist(perm["null"], bins=20, color="#9ec5f4", edgecolor="white", linewidth=1, label="shuffled labels (null)")
    ax.axvline(perm["true_acc"], color=SERIES[1], lw=1.5, label="true labels")
    ax.axvline(1 / 8, color=INK2, lw=0.8, ls="--", label="chance (1/8)")
    ax.set_xlabel("Test accuracy (linear classifier on signature)")
    ax.set_ylabel("Count")
    ax.legend(loc="upper center", fontsize=6)
    _save(fig, out, "fig_permutation")

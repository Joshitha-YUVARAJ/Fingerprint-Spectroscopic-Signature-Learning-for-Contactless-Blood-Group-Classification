"""Web UI for FSSL-Net (research demo).

    python app.py            ->  http://127.0.0.1:7860

Upload a fingerprint image (or pick a held-out test example), optionally degrade it with
the contactless acquisition simulator, and inspect the prediction together with the
preprocessed input, its power spectrum, the spectroscopic signature and the
spectral-guided attention map.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from fssl import ABO_GROUPS, CLASSES, RH_GROUPS  # noqa: E402
from fssl.config import VARIANTS, Config  # noqa: E402
from fssl.contactless import simulate  # noqa: E402
from fssl.figures import SEQ, SERIES  # noqa: E402
from fssl.preprocessing import preprocess, to_gray, trim_borders  # noqa: E402
from fssl.spectral import SpectralSignature  # noqa: E402
from fssl.train import build_model  # noqa: E402

RUN = ROOT / "outputs" / "main"
CFG = Config.load(RUN / "config.json") if (RUN / "config.json").exists() else Config()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS = json.loads((RUN / "results.json").read_text()) if (RUN / "results.json").exists() else {}

AVAILABLE = [v for v in VARIANTS if (RUN / f"{v}.pt").exists()]
_models: dict = {}
_sig = SpectralSignature(CFG.img_size, CFG.n_radial, CFG.n_angular, CFG.gabor_wavelengths,
                         CFG.gabor_orientations, CFG.gabor_ksize, CFG.wavelet_levels,
                         learnable_gabor=False).eval()


def get_model(variant: str):
    if variant not in _models:
        m = build_model(CFG, variant)
        m.load_state_dict(torch.load(RUN / f"{variant}.pt", map_location="cpu"))
        _models[variant] = m.to(DEVICE).eval()
    return _models[variant]


def label_of(v: str) -> str:
    acc = RESULTS.get("deep", {}).get(v, {}).get("report", {}).get("metrics", {}).get("accuracy")
    return f"{VARIANTS[v]['label']}" + (f"  (test acc. {100 * acc:.1f}%)" if acc is not None else "")


CHOICES = [(label_of(v), v) for v in AVAILABLE]


def test_examples() -> list:
    """One held-out test image per class (never seen during training)."""
    try:
        import glob
        z = np.load(glob.glob(str(ROOT / "cache" / "*.npz"))[0])
        test = json.loads((RUN / "splits.json").read_text())["test"]
        out = []
        for k in range(len(CLASSES)):
            i = next(i for i in test if z["labels"][i] == k)
            out.append([str(z["paths"][i]), 0])
        return out
    except Exception:
        return []


def spectrum_image(img: np.ndarray) -> np.ndarray:
    x = img.astype(np.float32) - img.mean()
    w = np.outer(np.hanning(x.shape[0]), np.hanning(x.shape[1]))
    s = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(x * w))) ** 2)
    s = (s - s.min()) / (s.max() - s.min() + 1e-8)
    return (plt.get_cmap("magma")(s)[..., :3] * 255).astype(np.uint8)


def attention_overlay(img: np.ndarray, attn: np.ndarray | None) -> np.ndarray | None:
    if attn is None:
        return None
    h = cv2.resize(attn.astype(np.float32), img.shape[::-1], interpolation=cv2.INTER_CUBIC)
    h = (h - h.min()) / (h.max() - h.min() + 1e-8)
    heat = SEQ(h)[..., :3]
    base = np.repeat(img[..., None] / 255.0, 3, axis=2)
    return ((0.5 * base + 0.5 * heat) * 255).astype(np.uint8)


def signature_plot(vec: np.ndarray):
    r = np.linspace(1.5 / CFG.img_size, 0.5, CFG.n_radial)
    th = np.arange(CFG.n_angular) * 180 / CFG.n_angular
    from matplotlib.figure import Figure  # not pyplot: avoids a global figure registry (memory leak)
    fig = Figure(figsize=(8, 2.6))
    ax = fig.subplots(1, 2)
    ax[0].plot(r, vec[:CFG.n_radial], color=SERIES[0], lw=2)
    ax[0].set_xlabel("spatial frequency r (cycles/pixel)")
    ax[0].set_ylabel("log power")
    ax[0].set_title("Radial (ridge-frequency) spectrum")
    ax[1].plot(th, vec[CFG.n_radial:CFG.n_radial + CFG.n_angular], color=SERIES[1], lw=2)
    ax[1].set_xlabel("orientation θ (degrees)")
    ax[1].set_title("Angular (orientation) spectrum")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    return fig


@torch.no_grad()
def predict(image, severity, variant):
    if image is None:
        raise gr.Error("Please upload a fingerprint image or pick an example.")
    if variant not in AVAILABLE:
        raise gr.Error("No trained checkpoint found. Run `python run_all.py` first.")
    gray = to_gray(np.asarray(image))
    if severity > 0:
        gray = simulate(trim_borders(gray), int(severity), np.random.default_rng(0))
    prep = preprocess(gray, CFG.img_size)
    x = torch.from_numpy(prep.astype(np.float32) / 127.5 - 1.0)[None, None]

    out = get_model(variant)(x.to(DEVICE))
    p = F.softmax(out["logits"].float(), 1)[0].cpu().numpy()
    attn = out["attn"][0].float().cpu().numpy() if "attn" in out else None

    blood = {c: float(p[i]) for i, c in enumerate(CLASSES)}
    abo = {g: float(sum(p[i] for i, c in enumerate(CLASSES) if c[:-1] == g)) for g in ABO_GROUPS}
    rh = {("Rh positive" if g == "+" else "Rh negative"): float(sum(p[i] for i, c in enumerate(CLASSES) if c[-1] == g))
          for g in RH_GROUPS}
    top = CLASSES[int(p.argmax())]
    summary = (f"### Predicted blood group: **{top}**  ({100 * p.max():.1f}% confidence)\n"
               f"Model: {VARIANTS[variant]['label']} · contactless severity {int(severity)} · device {DEVICE.type.upper()}")
    vec = _sig(x)["vector"][0].numpy()
    shown_input = gray if gray.ndim == 2 else to_gray(gray)
    return (summary, blood, abo, rh, shown_input, prep, spectrum_image(prep),
            attention_overlay(prep, attn), signature_plot(vec))


DISCLAIMER = """
> **Research prototype, not a medical device.** Predictions come from a model trained on a public
> benchmark whose labels could not be verified as serological (see *Threats to Validity* in the paper).
> **Never use this output for transfusion or any clinical decision.** Blood group must be confirmed by
> standard serological typing.
"""

with gr.Blocks(title="FSSL-Net Blood Group Demo") as demo:
    gr.Markdown("# Fingerprint Spectroscopic Signature Learning\n"
                "Contactless blood group classification demo (FSSL-Net). Upload a fingerprint and press **Predict**.")
    gr.Markdown(DISCLAIMER)
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(label="Fingerprint image (contact scan or finger photo)", type="numpy",
                           image_mode="L", height=260)
            sev = gr.Slider(0, 4, value=0, step=1, label="Contactless simulation severity (0 = off)")
            var = gr.Dropdown(CHOICES, value="fssl_full" if "fssl_full" in AVAILABLE else (AVAILABLE or [None])[0],
                              label="Model")
            btn = gr.Button("Predict", variant="primary")
            ex = test_examples()
            if ex:
                gr.Examples(ex, inputs=[inp, sev], label="Held-out test examples (one per true class: "
                            + ", ".join(CLASSES) + ")")
        with gr.Column(scale=2):
            summary = gr.Markdown()
            with gr.Row():
                out_blood = gr.Label(label="Blood group (8 classes)", num_top_classes=8)
                with gr.Column():
                    out_abo = gr.Label(label="ABO type", num_top_classes=4)
                    out_rh = gr.Label(label="Rh factor", num_top_classes=2)
    with gr.Row():
        img_in = gr.Image(label="Model input (after simulation)", height=200)
        img_prep = gr.Image(label="Preprocessed (128×128)", height=200)
        img_spec = gr.Image(label="Log power spectrum", height=200)
        img_attn = gr.Image(label="Spectral-guided attention (FSSL-Net only)", height=200)
    sig_plot = gr.Plot(label="Spectroscopic signature")

    btn.click(predict, [inp, sev, var],
              [summary, out_blood, out_abo, out_rh, img_in, img_prep, img_spec, img_attn, sig_plot])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, theme=gr.themes.Soft())

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fssl.config import VARIANTS, Config  # noqa: E402
from fssl.contactless import simulate  # noqa: E402
from fssl.data import canonical_label  # noqa: E402
from fssl.evaluate import full_report, marginal  # noqa: E402
from fssl.preprocessing import preprocess  # noqa: E402
from fssl.spectral import SpectralSignature  # noqa: E402
from fssl.train import SupConLoss, build_model  # noqa: E402


def ridge_image(period=8.0, angle=0.3, size=128):
    yy, xx = np.mgrid[0:size, 0:size]
    u = xx * np.cos(angle) + yy * np.sin(angle)
    return (127 + 100 * np.sin(2 * np.pi * u / period)).astype(np.uint8)


def test_labels():
    assert canonical_label("A+") == "A+"
    assert canonical_label("ab_neg") == "AB-"
    assert canonical_label("O positive") == "O+"
    assert canonical_label("misc") is None


def test_preprocess_and_simulate_shapes():
    img = ridge_image(size=103)[:, :96]
    assert preprocess(img, 128).shape == (128, 128)
    for s in range(5):
        assert simulate(img, s).shape == img.shape


def test_signature_recovers_ridge_frequency():
    sig = SpectralSignature(128)
    for period in (6.0, 10.0):
        x = torch.from_numpy(ridge_image(period).astype(np.float32) / 127.5 - 1)[None, None]
        out = sig(x)
        assert out["vector"].shape == (1, sig.dim)
        dom = out["vector"][0, sig.n_radial + sig.n_angular + 3].item() / 10
        assert abs(dom - 1 / period) < 0.02, (period, dom)


def test_all_variants_forward_backward():
    cfg = Config()
    x = torch.randn(4, 1, 128, 128)
    for v in VARIANTS:
        m = build_model(cfg, v)
        out = m(x)
        assert out["logits"].shape == (4, 8)
        loss = out["logits"].sum() + SupConLoss()(out["proj"], torch.tensor([0, 0, 1, 1]))
        loss.backward()


def test_learnable_gabor_receives_gradient():
    m = build_model(Config(), "fssl_full")
    m(torch.randn(2, 1, 128, 128))["logits"].sum().backward()
    assert m.spectral.signature.gabor.log_lambda.grad is not None


def test_metrics_and_marginals():
    y = np.array([0, 1, 2, 3, 4, 5, 6, 7])
    prob = np.eye(8)
    rep = full_report(y, prob, n_boot=10)
    assert rep["metrics"]["accuracy"] == 1.0
    assert marginal(y, prob, "abo")["accuracy"] == 1.0
    assert marginal(y, prob, "rh")["accuracy"] == 1.0

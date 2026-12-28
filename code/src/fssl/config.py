"""Experiment configuration."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Config:
    # data
    data_root: str = "data/dataset_blood_group"
    cache_dir: str = "cache"
    output_dir: str = "outputs/main"
    img_size: int = 128
    val_frac: float = 0.15
    test_frac: float = 0.15
    dedup: bool = True  # duplicate-aware (perceptual hash grouped) splitting
    seed: int = 42

    # spectroscopic signature
    n_radial: int = 32
    n_angular: int = 36
    gabor_wavelengths: tuple = (4.0, 6.0, 8.0, 11.0)
    gabor_orientations: int = 8
    gabor_ksize: int = 17
    wavelet_levels: int = 3

    # model
    backbone: str = "seresnet"  # seresnet | resnet18 | mobilenetv3
    pretrained: bool = False
    embed_dim: int = 256
    attn_heads: int = 4
    dropout: float = 0.3

    # optimisation
    epochs: int = 60
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.05
    warmup_epochs: int = 3
    label_smoothing: float = 0.1
    supcon_weight: float = 0.1
    supcon_temperature: float = 0.1
    patience: int = 15
    num_workers: int = 0
    device: str = "auto"

    # evaluation
    bootstrap: int = 1000
    permutations: int = 1000
    robustness_levels: tuple = (0, 1, 2, 3, 4)

    extra: dict = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        d = json.loads(Path(path).read_text())
        for k in ("gabor_wavelengths", "robustness_levels"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)


# Model variants used for the main comparison and the ablation study.
VARIANTS = {
    "fssl_full": dict(label="FSSL-Net (proposed)", spatial=True, spectral=True,
                      fusion="attention", learnable_gabor=True, supcon=True),
    "spatial_only": dict(label="Spatial branch only (SE-ResNet)", spatial=True, spectral=False,
                         fusion="none", learnable_gabor=True, supcon=False),
    "spectral_only": dict(label="Spectral branch only", spatial=False, spectral=True,
                          fusion="none", learnable_gabor=True, supcon=False),
    "fixed_gabor": dict(label="w/o learnable Gabor bank", spatial=True, spectral=True,
                        fusion="attention", learnable_gabor=False, supcon=True),
    "concat_fusion": dict(label="w/o spectral-guided attention (concat)", spatial=True, spectral=True,
                          fusion="concat", learnable_gabor=True, supcon=True),
    "no_supcon": dict(label="w/o supervised contrastive loss", spatial=True, spectral=True,
                      fusion="attention", learnable_gabor=True, supcon=False),
    "resnet18": dict(label="ResNet-18", spatial=True, spectral=False, fusion="none",
                     learnable_gabor=True, supcon=False, backbone="resnet18"),
    "mobilenetv3": dict(label="MobileNetV3-Small", spatial=True, spectral=False, fusion="none",
                        learnable_gabor=True, supcon=False, backbone="mobilenetv3"),
}

MAIN_COMPARISON = ["resnet18", "mobilenetv3", "spatial_only", "spectral_only", "fssl_full"]
ABLATIONS = ["fssl_full", "spatial_only", "spectral_only", "fixed_gabor", "concat_fusion", "no_supcon"]
ROBUSTNESS_MODELS = ["fssl_full", "spatial_only", "spectral_only"]

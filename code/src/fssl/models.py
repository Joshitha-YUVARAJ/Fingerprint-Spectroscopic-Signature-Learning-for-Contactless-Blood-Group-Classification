"""FSSL-Net: dual-branch spatial / spectroscopic network with spectral-guided attention."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .spectral import SpectralSignature


# ----------------------------------------------------------------------------- spatial branch
class SEBlock(nn.Module):
    def __init__(self, c: int, r: int = 8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(inplace=True), nn.Linear(c // r, c), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x.mean(dim=(2, 3)))[:, :, None, None]


class ResSEBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), SEBlock(cout))
        self.skip = (nn.Identity() if stride == 1 and cin == cout else
                     nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)))

    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))


class SEResNetEncoder(nn.Module):
    """Compact residual SE encoder; 128x128 input -> 256 x 8 x 8 feature map."""

    def __init__(self, widths=(32, 64, 128, 256), out_dim: int = 256):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, widths[0], 3, 2, 1, bias=False), nn.BatchNorm2d(widths[0]),
                                  nn.ReLU(inplace=True))
        layers, cin = [], widths[0]
        for i, w in enumerate(widths):
            layers += [ResSEBlock(cin, w, 1 if i == 0 else 2), ResSEBlock(w, w)]
            cin = w
        self.layers = nn.Sequential(*layers)
        self.proj = nn.Identity() if cin == out_dim else nn.Conv2d(cin, out_dim, 1)
        self.out_dim = out_dim

    def forward(self, x):
        return self.proj(self.layers(self.stem(x)))


class TorchvisionEncoder(nn.Module):
    def __init__(self, name: str, out_dim: int = 256, pretrained: bool = False):
        super().__init__()
        import torchvision.models as tvm
        if name == "resnet18":
            m = tvm.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
            self.features = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
            c = 512
        elif name == "mobilenetv3":
            m = tvm.mobilenet_v3_small(weights="IMAGENET1K_V1" if pretrained else None)
            self.features, c = m.features, 576
        else:
            raise ValueError(name)
        self.proj = nn.Conv2d(c, out_dim, 1)
        self.out_dim = out_dim

    def forward(self, x):
        return self.proj(self.features(x.repeat(1, 3, 1, 1)))


def build_spatial(backbone: str, out_dim: int, pretrained: bool) -> nn.Module:
    return SEResNetEncoder(out_dim=out_dim) if backbone == "seresnet" else TorchvisionEncoder(backbone, out_dim, pretrained)


# ----------------------------------------------------------------------------- spectral branch
class SpectralEncoder(nn.Module):
    """Learnable signature (Gabor) + polar-spectrum CNN + signature MLP -> embedding."""

    def __init__(self, cfg, learnable_gabor: bool, out_dim: int = 256):
        super().__init__()
        self.signature = SpectralSignature(cfg.img_size, cfg.n_radial, cfg.n_angular, cfg.gabor_wavelengths,
                                           cfg.gabor_orientations, cfg.gabor_ksize, cfg.wavelet_levels,
                                           learnable_gabor)
        self.polar_cnn = nn.Sequential(
            nn.BatchNorm2d(1),
            nn.Conv2d(1, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.mlp = nn.Sequential(nn.BatchNorm1d(self.signature.dim), nn.Linear(self.signature.dim, 256), nn.GELU(),
                                 nn.Dropout(0.2), nn.Linear(256, 128))
        self.out = nn.Sequential(nn.Linear(256, out_dim), nn.LayerNorm(out_dim), nn.GELU())

    def forward(self, x):
        sig = self.signature(x)
        return self.out(torch.cat([self.polar_cnn(sig["polar"]), self.mlp(sig["vector"])], 1)), sig


# ----------------------------------------------------------------------------- fusion
class SpectralGuidedAttention(nn.Module):
    """The spectral embedding queries the spatial token grid (cross-attention), so ridge
    regions whose local texture agrees with the global spectroscopic signature are
    emphasised. A learned gate then mixes global spatial and attended features."""

    def __init__(self, dim: int, heads: int, n_tokens: int, dropout: float = 0.1):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Sequential(nn.Linear(2 * dim, dim), nn.Sigmoid())
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, fmap, s):
        tokens = self.norm_kv(fmap.flatten(2).transpose(1, 2) + self.pos)
        a, w = self.attn(s[:, None], tokens, tokens, need_weights=True)
        h = self.norm(a[:, 0] + s)
        g = fmap.mean(dim=(2, 3))
        k = self.gate(torch.cat([g, h], 1))
        z = k * g + (1 - k) * h
        return z + self.ffn(z), w[:, 0]  # attention over tokens: B x N


class FSSLNet(nn.Module):
    def __init__(self, cfg, n_classes: int = 8, spatial: bool = True, spectral: bool = True,
                 fusion: str = "attention", learnable_gabor: bool = True, backbone: str | None = None, **_):
        super().__init__()
        d = cfg.embed_dim
        self.use_spatial, self.use_spectral, self.fusion = spatial, spectral, fusion
        if spatial:
            self.spatial = build_spatial(backbone or cfg.backbone, d, cfg.pretrained)
            with torch.no_grad():
                was = self.spatial.training
                self.spatial.eval()
                fm = self.spatial(torch.zeros(1, 1, cfg.img_size, cfg.img_size))
                self.spatial.train(was)
            self.fmap_hw = fm.shape[-2:]
        if spectral:
            self.spectral = SpectralEncoder(cfg, learnable_gabor, d)
        if spatial and spectral:
            if fusion == "attention":
                self.fuse = SpectralGuidedAttention(d, cfg.attn_heads, self.fmap_hw.numel())
            else:
                self.fuse = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg.dropout))
        self.classifier = nn.Linear(d, n_classes)
        self.proj = nn.Sequential(nn.Linear(d, d), nn.ReLU(inplace=True), nn.Linear(d, 128))

    def forward(self, x):
        out = {}
        if self.use_spatial:
            fmap = self.spatial(x)
            out["fmap"] = fmap
        if self.use_spectral:
            s, sig = self.spectral(x)
            out["signature"] = sig["vector"]
        if self.use_spatial and self.use_spectral:
            if self.fusion == "attention":
                z, w = self.fuse(fmap, s)
                out["attn"] = w.reshape(-1, *self.fmap_hw)
            else:
                z = self.fuse(torch.cat([fmap.mean(dim=(2, 3)), s], 1))
        elif self.use_spatial:
            z = fmap.mean(dim=(2, 3))
        else:
            z = s
        emb = self.head(z)
        out.update(logits=self.classifier(emb), embedding=emb, proj=F.normalize(self.proj(emb), dim=1))
        return out


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

"""Fingerprint spectroscopic signature.

A fingerprint is a quasi-periodic ridge texture, so -- by analogy with optical
spectroscopy, which decomposes light into its frequency components -- we decompose
the ridge pattern into spatial-frequency components and read off a *spectroscopic
signature*. The module is fully differentiable and runs on the GPU:

* polar power spectrum ``P(r, theta)`` of the Hann-windowed image
  (the "spectrogram" fed to the learnable spectral CNN);
* radial profile (ridge-frequency spectrum) and angular profile (orientation spectrum);
* scalar descriptors: spectral entropy, centroid, spread, dominant ridge frequency,
  angular entropy, spectral flatness;
* a *learnable* quadrature Gabor filter bank (energy mean / std per filter);
* multi-level Haar wavelet sub-band log-energies.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnableGaborBank(nn.Module):
    """Quadrature Gabor bank whose wavelength, orientation, envelope width and aspect
    ratio are trainable parameters (initialised to a classical fingerprint bank)."""

    def __init__(self, wavelengths=(4.0, 6.0, 8.0, 11.0), n_orient: int = 8, ksize: int = 17,
                 learnable: bool = True):
        super().__init__()
        lam = torch.tensor(wavelengths, dtype=torch.float32)
        th = torch.arange(n_orient, dtype=torch.float32) * math.pi / n_orient
        lam, th = torch.meshgrid(lam, th, indexing="ij")
        lam, th = lam.reshape(-1), th.reshape(-1)
        params = dict(theta=th, log_lambda=lam.log(), log_sigma=(0.56 * lam).log(),
                      log_gamma=torch.full_like(lam, math.log(0.5)))
        for k, v in params.items():
            setattr(self, k, nn.Parameter(v, requires_grad=learnable))
        r = torch.arange(ksize, dtype=torch.float32) - ksize // 2
        yy, xx = torch.meshgrid(r, r, indexing="ij")
        self.register_buffer("xx", xx.clone())  # meshgrid returns views; buffers must own memory
        self.register_buffer("yy", yy.clone())
        self.n_filters = lam.numel()

    def kernels(self) -> torch.Tensor:
        th = self.theta[:, None, None]
        lam = self.log_lambda.exp().clamp(2.5, 32)[:, None, None]
        sig = self.log_sigma.exp().clamp(1.0, 16)[:, None, None]
        gam = self.log_gamma.exp().clamp(0.2, 2.0)[:, None, None]
        xr = self.xx * torch.cos(th) + self.yy * torch.sin(th)
        yr = -self.xx * torch.sin(th) + self.yy * torch.cos(th)
        env = torch.exp(-(xr ** 2 + (gam * yr) ** 2) / (2 * sig ** 2))
        even = env * torch.cos(2 * math.pi * xr / lam)
        odd = env * torch.sin(2 * math.pi * xr / lam)
        even = even - even.mean(dim=(1, 2), keepdim=True)  # zero DC response
        k = torch.cat([even, odd], 0)
        k = k / (k.flatten(1).norm(dim=1)[:, None, None] + 1e-8)
        return k[:, None]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.kernels()
        r = F.conv2d(x, k, padding=k.shape[-1] // 2)
        even, odd = r.chunk(2, dim=1)
        return torch.sqrt(even ** 2 + odd ** 2 + 1e-8)  # B x F x H x W energy maps


def _haar_kernels() -> torch.Tensor:
    ll = torch.tensor([[1, 1], [1, 1]], dtype=torch.float32) / 2
    lh = torch.tensor([[1, 1], [-1, -1]], dtype=torch.float32) / 2
    hl = torch.tensor([[1, -1], [1, -1]], dtype=torch.float32) / 2
    hh = torch.tensor([[1, -1], [-1, 1]], dtype=torch.float32) / 2
    return torch.stack([ll, lh, hl, hh])[:, None]


class SpectralSignature(nn.Module):
    N_SCALARS = 6

    def __init__(self, img_size: int = 128, n_radial: int = 32, n_angular: int = 36,
                 gabor_wavelengths=(4.0, 6.0, 8.0, 11.0), gabor_orientations: int = 8,
                 gabor_ksize: int = 17, wavelet_levels: int = 3, learnable_gabor: bool = True,
                 band=(0.04, 0.35)):
        super().__init__()
        self.img_size, self.levels = img_size, wavelet_levels
        n = img_size
        w1 = torch.hann_window(n, periodic=False)
        self.register_buffer("window", torch.outer(w1, w1)[None, None])

        # polar sampling grid of the centred spectrum (normalised frequency in cycles/pixel)
        r = torch.linspace(1.5 / n, 0.5, n_radial)
        t = torch.arange(n_angular, dtype=torch.float32) * math.pi / n_angular
        rr, tt = torch.meshgrid(r, t, indexing="ij")
        cx = (n // 2)  # DC location after fftshift
        px = cx + rr * n * torch.cos(tt)
        py = cx - rr * n * torch.sin(tt)
        grid = torch.stack([px / (n - 1) * 2 - 1, py / (n - 1) * 2 - 1], -1)
        self.register_buffer("grid", grid[None])  # 1 x R x A x 2
        self.register_buffer("radii", r)
        self.register_buffer("band_mask", (r >= band[0]) & (r <= band[1]))

        self.gabor = LearnableGaborBank(gabor_wavelengths, gabor_orientations, gabor_ksize, learnable_gabor)
        self.register_buffer("haar", _haar_kernels())
        self.n_radial, self.n_angular = n_radial, n_angular
        self.dim = n_radial + n_angular + self.N_SCALARS + 2 * self.gabor.n_filters + 3 * wavelet_levels + 1

    # ------------------------------------------------------------------ parts
    def polar_spectrum(self, x: torch.Tensor) -> torch.Tensor:
        xw = (x - x.mean(dim=(2, 3), keepdim=True)) * self.window
        spec = torch.fft.fftshift(torch.fft.fft2(xw.float()), dim=(-2, -1))
        logp = torch.log1p(spec.abs() ** 2 / x.shape[-1])
        return F.grid_sample(logp, self.grid.expand(x.shape[0], -1, -1, -1),
                             mode="bilinear", align_corners=True)  # B x 1 x R x A

    def scalar_descriptors(self, polar: torch.Tensor) -> torch.Tensor:
        p = torch.expm1(polar[:, 0, self.band_mask]).clamp_min(1e-8)  # B x Rb x A (linear power)
        r = self.radii[self.band_mask]
        pn = p / p.sum(dim=(1, 2), keepdim=True)
        ent = -(pn * pn.log()).sum(dim=(1, 2)) / math.log(pn[0].numel())
        pr = pn.sum(2)  # radial marginal
        cen = (pr * r).sum(1)
        spread = torch.sqrt((pr * (r - cen[:, None]) ** 2).sum(1))
        dom = r[pr.argmax(1)]
        pa = pn.sum(1)  # angular marginal
        ang_ent = -(pa * pa.log()).sum(1) / math.log(pa.shape[1])
        flat = torch.exp(p.log().mean(dim=(1, 2))) / p.mean(dim=(1, 2))
        return torch.stack([ent, cen * 10, spread * 10, dom * 10, ang_ent, flat], 1)

    def wavelet_energies(self, x: torch.Tensor) -> torch.Tensor:
        feats, ll = [], x
        for _ in range(self.levels):
            if ll.shape[-1] % 2:
                ll = F.pad(ll, (0, 1, 0, 1), mode="replicate")
            sub = F.conv2d(ll, self.haar, stride=2)
            ll = sub[:, :1]
            feats.append(torch.log1p(sub[:, 1:].pow(2).mean(dim=(2, 3))))
        feats.append(torch.log1p(ll.pow(2).mean(dim=(2, 3))))
        return torch.cat(feats, 1)

    def forward(self, x: torch.Tensor) -> dict:
        with torch.autocast(x.device.type, enabled=False):  # fp32: spectra overflow in fp16
            return self._forward(x.float())

    def _forward(self, x: torch.Tensor) -> dict:
        polar = self.polar_spectrum(x)
        radial = polar.mean(-1).flatten(1)
        angular = polar[:, :, self.band_mask].mean(-2).flatten(1)
        g = self.gabor(x)
        gab = torch.cat([g.mean(dim=(2, 3)), g.std(dim=(2, 3))], 1)
        vec = torch.cat([radial, angular, self.scalar_descriptors(polar), gab, self.wavelet_energies(x)], 1)
        return dict(vector=vec, polar=polar, gabor_maps=g)

    def feature_names(self) -> list[str]:
        names = [f"radial_{i}" for i in range(self.n_radial)] + [f"angular_{i}" for i in range(self.n_angular)]
        names += ["spec_entropy", "spec_centroid", "spec_spread", "dominant_freq", "angular_entropy", "spec_flatness"]
        names += [f"gabor_mean_{i}" for i in range(self.gabor.n_filters)]
        names += [f"gabor_std_{i}" for i in range(self.gabor.n_filters)]
        for l in range(self.levels):
            names += [f"wav{l + 1}_{b}" for b in ("LH", "HL", "HH")]
        return names + [f"wav{self.levels}_LL"]

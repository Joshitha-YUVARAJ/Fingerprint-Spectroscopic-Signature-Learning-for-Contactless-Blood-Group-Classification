"""Contactless acquisition simulator.

Contactless (camera-based) finger photos differ from contact sensor impressions in
predictable ways [Priesnitz et al., 2021]: the finger is a curved 3-D surface imaged
by perspective projection, ridge-valley contrast is lower, focus is imperfect,
illumination is uneven and the image is usually JPEG-compressed. ``simulate`` applies
these degradations with a single severity knob (0 = identity, 4 = strongest) so that
models trained on contact impressions can be stress-tested under contactless
conditions.
"""
from __future__ import annotations

import cv2
import numpy as np

# Calibrated for ~500 dpi crops with a ridge period of ~5 px: blur stays below the
# ridge half-period so ridges are attenuated, not erased.
# severity -> (curvature, blur sigma, contrast, illum. gradient, noise std, jpeg q, rotation deg)
LEVELS = {
    0: (0.00, 0.0, 1.00, 0.00, 0.0, 100, 0),
    1: (0.20, 0.3, 0.90, 0.10, 2.0, 92, 5),
    2: (0.35, 0.5, 0.80, 0.20, 4.0, 85, 10),
    3: (0.50, 0.7, 0.70, 0.30, 6.0, 75, 15),
    4: (0.65, 0.9, 0.60, 0.40, 8.0, 65, 20),
}


def _curvature_warp(img: np.ndarray, k: float) -> np.ndarray:
    """Project a flat print onto a cylinder (finger) viewed frontally.

    A point at horizontal position u on the cylinder of radius R appears at
    x = R*sin(u/R): ridges compress towards the finger sides.
    """
    if k <= 0:
        return img
    h, w = img.shape
    cx = (w - 1) / 2
    xs = (np.arange(w) - cx) / cx  # [-1, 1] in the *image*
    theta_max = np.pi / 2 * k + 1e-6
    # inverse map: image x -> arc position u on the unrolled print
    u = np.arcsin(np.clip(xs * np.sin(theta_max), -1, 1)) / theta_max
    map_x = np.tile((u * cx + cx).astype(np.float32), (h, 1))
    map_y = np.repeat(np.arange(h, dtype=np.float32)[:, None], w, 1)
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def simulate(img: np.ndarray, severity: int, rng: np.random.Generator | None = None) -> np.ndarray:
    if severity <= 0:
        return img
    rng = rng or np.random.default_rng(0)
    curv, sigma, contrast, grad, noise, q, rot = LEVELS[int(severity)]
    out = img.astype(np.uint8)
    if out.ndim == 3:
        out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    h, w = out.shape

    out = _curvature_warp(out, curv)
    angle = rng.uniform(-rot, rot)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    if sigma > 0:
        out = cv2.GaussianBlur(out, (0, 0), sigma)

    f = out.astype(np.float32)
    f = (f - f.mean()) * contrast + f.mean()
    phi = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ramp = (np.cos(phi) * (xx / w - 0.5) + np.sin(phi) * (yy / h - 0.5)) * 2
    f = f * (1 + grad * ramp)
    f = f + rng.normal(0, noise, f.shape)
    out = np.clip(f, 0, 255).astype(np.uint8)

    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE) if ok else out

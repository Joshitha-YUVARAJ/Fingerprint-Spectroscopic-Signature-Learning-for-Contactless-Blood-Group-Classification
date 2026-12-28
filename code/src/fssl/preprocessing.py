"""Acquisition-agnostic fingerprint preprocessing.

The same pipeline is applied to contact (sensor) and contactless (camera) captures so
that the downstream spectroscopic signature is computed on a normalised ridge image:

    grey -> border trim -> finger ROI segmentation -> tight crop -> CLAHE -> ridge normalisation
         -> aspect-preserving resize to a square canvas
"""
from __future__ import annotations

import cv2
import numpy as np


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def trim_borders(gray: np.ndarray, frame: int = 2, max_trim: float = 0.25) -> np.ndarray:
    """Strip constant scanner padding (e.g. black columns) and the thin frame line."""
    g = gray
    lim_r, lim_c = int(max_trim * g.shape[0]), int(max_trim * g.shape[1])
    t = b = l = r = 0
    while t < lim_r and g[t].std() < 2:
        t += 1
    while b < lim_r and g[g.shape[0] - 1 - b].std() < 2:
        b += 1
    while l < lim_c and g[:, l].std() < 2:
        l += 1
    while r < lim_c and g[:, g.shape[1] - 1 - r].std() < 2:
        r += 1
    g = g[t:g.shape[0] - b, l:g.shape[1] - r]
    if min(g.shape) > 4 * frame + 16:
        g = g[frame:-frame, frame:-frame]
    return g


def segment_roi(gray: np.ndarray, block: int = 8, thresh: float = 0.08) -> np.ndarray:
    """Block-variance foreground mask (ridge regions have high local variance)."""
    g = gray.astype(np.float32) / 255.0
    mean = cv2.blur(g, (block, block))
    var = cv2.blur(g * g, (block, block)) - mean * mean
    std = np.sqrt(np.clip(var, 0, None))
    mask = (std > thresh * std.max() if std.max() > 0 else np.ones_like(std, bool)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (block * 2 + 1, block * 2 + 1))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n > 1:  # keep the largest component (the finger)
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (lab == largest).astype(np.uint8)
    return mask


def crop_to_mask(gray: np.ndarray, mask: np.ndarray, margin: int = 4) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if len(xs) < 0.05 * mask.size:  # segmentation failed, keep the full frame
        return gray
    y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin + 1, gray.shape[0])
    x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin + 1, gray.shape[1])
    return gray[y0:y1, x0:x1]


def ridge_normalise(gray: np.ndarray, m0: float = 128.0, v0: float = 3600.0) -> np.ndarray:
    """Hong-Wan-Jain mean/variance normalisation."""
    g = gray.astype(np.float32)
    m, v = g.mean(), g.var() + 1e-6
    d = np.sqrt(v0 * (g - m) ** 2 / v)
    out = np.where(g > m, m0 + d, m0 - d)
    return np.clip(out, 0, 255).astype(np.uint8)


def resize_pad(gray: np.ndarray, size: int) -> np.ndarray:
    h, w = gray.shape
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    r = cv2.resize(gray, (nw, nh), interpolation=interp)
    canvas = np.full((size, size), int(np.median(r)), np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = r
    return canvas


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def preprocess(img: np.ndarray, size: int = 128) -> np.ndarray:
    """Full preprocessing; returns a uint8 ``size x size`` ridge image."""
    gray = trim_borders(to_gray(img))
    gray = crop_to_mask(gray, segment_roi(gray))
    gray = _CLAHE.apply(gray)
    gray = ridge_normalise(gray)
    return resize_pad(gray, size)


def dhash(img: np.ndarray, hash_size: int = 8) -> int:
    """Difference hash used for duplicate-aware data splitting."""
    g = cv2.resize(to_gray(img), (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))

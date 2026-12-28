"""Dataset discovery, duplicate-aware splitting, caching and augmentation."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from tqdm import tqdm

from . import CLASSES
from .contactless import simulate
from .preprocessing import dhash, preprocess, to_gray, trim_borders

IMG_EXT = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def canonical_label(name: str) -> str | None:
    """Map folder names such as 'A+', 'a_pos', 'AB_negative', 'O positive' to a class."""
    s = name.upper().replace(" ", "").replace("_", "").replace("-", "-")
    s = re.sub(r"(POSITIVE|POS|PLUS)$", "+", s)
    s = re.sub(r"(NEGATIVE|NEG|MINUS)$", "-", s)
    return s if s in CLASSES else None


def discover(root: str | Path) -> tuple[list[Path], np.ndarray]:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"dataset root not found: {root}")
    paths, labels = [], []
    for d in sorted(p for p in root.rglob("*") if p.is_dir()):
        lab = canonical_label(d.name)
        if lab is None:
            continue
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in IMG_EXT:
                paths.append(f)
                labels.append(CLASSES.index(lab))
    if not paths:
        raise RuntimeError(f"no labelled images found under {root}; expected class folders {CLASSES}")
    return paths, np.asarray(labels, dtype=np.int64)


def read_image(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"cannot read {path}")
    return img


def load_cached(cfg) -> dict:
    """Pre-process every image once and cache (images, labels, hashes, paths)."""
    paths, labels = discover(cfg.data_root)
    key = hashlib.md5(json.dumps([str(Path(cfg.data_root).resolve()), len(paths), cfg.img_size]).encode()).hexdigest()[:10]
    cache = Path(cfg.cache_dir) / f"prep_{key}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        return dict(images=z["images"], labels=z["labels"], hashes=z["hashes"], paths=[Path(p) for p in z["paths"]])
    images = np.zeros((len(paths), cfg.img_size, cfg.img_size), np.uint8)
    hashes = np.zeros(len(paths), np.uint64)
    for i, p in enumerate(tqdm(paths, desc="preprocessing")):
        raw = read_image(p)
        images[i] = preprocess(raw, cfg.img_size)
        hashes[i] = np.uint64(dhash(raw))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, images=images, labels=labels, hashes=hashes, paths=np.array([str(p) for p in paths]))
    return dict(images=images, labels=labels, hashes=hashes, paths=paths)


def duplicate_report(labels: np.ndarray, hashes: np.ndarray) -> dict:
    groups = defaultdict(list)
    for i, h in enumerate(hashes):
        groups[int(h)].append(i)
    dup_groups = [g for g in groups.values() if len(g) > 1]
    conflicting = [g for g in dup_groups if len(set(labels[g].tolist())) > 1]
    return dict(n_images=int(len(labels)), n_unique=int(len(groups)),
                n_dup_groups=len(dup_groups), n_dup_images=int(sum(len(g) for g in dup_groups)),
                n_label_conflict_groups=len(conflicting))


def make_splits(labels: np.ndarray, hashes: np.ndarray, cfg) -> dict:
    """Stratified train/val/test split. With ``cfg.dedup`` all images sharing a
    perceptual hash are kept in the same partition to prevent near-duplicate leakage."""
    n = len(labels)
    if cfg.dedup:
        groups = defaultdict(list)
        for i, h in enumerate(hashes):
            groups[int(h)].append(i)
        members = list(groups.values())
        g_lab = np.array([Counter(labels[m].tolist()).most_common(1)[0][0] for m in members])
        g_idx = np.arange(len(members))
    else:
        members = [[i] for i in range(n)]
        g_lab, g_idx = labels.copy(), np.arange(n)

    strat = g_lab if min(Counter(g_lab.tolist()).values()) >= 3 else None
    tr_g, te_g = train_test_split(g_idx, test_size=cfg.test_frac, stratify=strat, random_state=cfg.seed)
    strat_tr = g_lab[tr_g] if strat is not None else None
    tr_g, va_g = train_test_split(tr_g, test_size=cfg.val_frac / (1 - cfg.test_frac),
                                  stratify=strat_tr, random_state=cfg.seed)
    expand = lambda gs: np.sort(np.concatenate([members[g] for g in gs])).astype(np.int64)
    return dict(train=expand(tr_g), val=expand(va_g), test=expand(te_g))


class FingerprintDataset(Dataset):
    """Returns ``(1 x H x W float tensor in [-1, 1], label)``."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, train: bool = False, seed: int = 0):
        self.images, self.labels, self.train = images, labels, train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.labels)

    def augment(self, img: np.ndarray) -> np.ndarray:
        r = self.rng
        h, w = img.shape
        M = cv2.getRotationMatrix2D((w / 2 + r.uniform(-4, 4), h / 2 + r.uniform(-4, 4)),
                                    r.uniform(-15, 15), r.uniform(0.9, 1.1))
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        if r.random() < 0.5:  # mild contactless-style degradation as augmentation
            img = simulate(img, int(r.integers(1, 3)), r)
        if r.random() < 0.5:
            f = img.astype(np.float32)
            f = (f - f.mean()) * r.uniform(0.8, 1.2) + f.mean() + r.uniform(-15, 15)
            img = np.clip(f, 0, 255).astype(np.uint8)
        return img

    def __getitem__(self, i):
        img = self.images[i]
        if self.train:
            img = self.augment(img)
        x = torch.from_numpy(img.astype(np.float32) / 127.5 - 1.0)[None]
        return x, int(self.labels[i])


def degraded_test_images(paths, idx, severity: int, size: int, seed: int = 0) -> np.ndarray:
    """Re-acquire test images under simulated contactless conditions, then preprocess."""
    rng = np.random.default_rng(seed + severity)
    out = np.zeros((len(idx), size, size), np.uint8)
    for j, i in enumerate(idx):
        clean = trim_borders(to_gray(read_image(paths[i])))  # acquisition starts from the bare finger
        out[j] = preprocess(simulate(clean, severity, rng), size)
    return out

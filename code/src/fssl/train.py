"""Training / inference loops for FSSL-Net and its variants."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import VARIANTS
from .data import FingerprintDataset
from .evaluate import core_metrics
from .models import FSSLNet, count_params


def get_device(cfg) -> torch.device:
    if cfg.device != "auto":
        return torch.device(cfg.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    torch.backends.cudnn.benchmark = True  # autotuned conv kernels (5-10x faster on small GPUs)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SupConLoss(nn.Module):
    """Supervised contrastive loss (Khosla et al., 2020) on L2-normalised projections."""

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.t = temperature

    def forward(self, z, y):
        with torch.autocast(z.device.type, enabled=False):  # fp32: logits up to 1/t
            return self._loss(z.float(), y)

    def _loss(self, z, y):
        sim = z @ z.T / self.t
        eye = torch.eye(len(y), device=z.device, dtype=torch.bool)
        sim = sim.masked_fill(eye, -1e9)
        pos = (y[:, None] == y[None]) & ~eye
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
        n_pos = pos.sum(1)
        valid = n_pos > 0
        if not valid.any():
            return z.sum() * 0
        return -((log_prob * pos).sum(1)[valid] / n_pos[valid]).mean()


def build_model(cfg, variant: str) -> FSSLNet:
    v = VARIANTS[variant]
    return FSSLNet(cfg, n_classes=8, **{k: v[k] for k in v if k not in ("label", "supcon")})


def make_loader(images, labels, cfg, train: bool, seed: int = 0):
    ds = FingerprintDataset(images, labels, train=train, seed=seed)
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=train, drop_last=train and len(ds) > cfg.batch_size,
                      num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available())


@torch.no_grad()
def predict(model, images, cfg, device, batch_size: int = 128, keep: tuple = ()) -> dict:
    model.eval()
    probs, extra = [], {k: [] for k in keep}
    for i in range(0, len(images), batch_size):
        x = torch.from_numpy(images[i:i + batch_size].astype(np.float32) / 127.5 - 1.0)[:, None].to(device)
        out = model(x)
        probs.append(F.softmax(out["logits"].float(), 1).cpu().numpy())
        for k in keep:
            if k in out:
                extra[k].append(out[k].float().cpu().numpy())
    res = dict(prob=np.concatenate(probs))
    res.update({k: np.concatenate(v) for k, v in extra.items() if v})
    return res


def cosine_lr(epoch_float: float, cfg) -> float:
    if epoch_float < cfg.warmup_epochs:
        return cfg.lr * epoch_float / max(cfg.warmup_epochs, 1e-8)
    p = (epoch_float - cfg.warmup_epochs) / max(cfg.epochs - cfg.warmup_epochs, 1)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))


def train_variant(cfg, variant: str, data: dict, splits: dict, out_dir: Path, log=print) -> dict:
    seed_everything(cfg.seed)
    device = get_device(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(cfg, variant).to(device)
    use_supcon = VARIANTS[variant]["supcon"] and cfg.supcon_weight > 0
    supcon = SupConLoss(cfg.supcon_temperature)

    X, Y = data["images"], data["labels"]
    tr, va = splits["train"], splits["val"]
    loader = make_loader(X[tr], Y[tr], cfg, train=True, seed=cfg.seed)
    counts = np.bincount(Y[tr], minlength=8).astype(np.float32)
    weights = torch.tensor(counts.sum() / (8 * np.maximum(counts, 1)), device=device)
    ce = nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg.label_smoothing)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best, best_epoch, wait, history = -1.0, 0, 0, []
    ckpt = out_dir / f"{variant}.pt"
    t0 = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        tot, n, correct = 0.0, 0, 0
        for it, (x, y) in enumerate(loader):
            for g in opt.param_groups:
                g["lr"] = cosine_lr(epoch + it / len(loader), cfg)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=amp):
                out = model(x)
                loss = ce(out["logits"], y)
                if use_supcon:
                    loss = loss + cfg.supcon_weight * supcon(out["proj"].float(), y)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):  # skip rare overflow batches instead of corrupting weights
                bad = [k for k, v in out.items() if torch.is_tensor(v) and not torch.isfinite(v).all()]
                log(f"[{variant}] non-finite loss at batch {it}; non-finite outputs: {bad}; "
                    f"input finite: {bool(torch.isfinite(x).all())}")
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(y)
            n += len(y)
            correct += (out["logits"].argmax(1) == y).sum().item()

        vp = predict(model, X[va], cfg, device)["prob"]
        vy = Y[va]
        vloss = float(F.nll_loss(torch.log(torch.from_numpy(vp) + 1e-9), torch.from_numpy(vy)))
        vm = core_metrics(vy, vp)
        history.append(dict(epoch=epoch + 1, train_loss=tot / n, train_acc=correct / n,
                            val_loss=vloss, val_acc=vm["accuracy"], val_f1=vm["f1"]))
        log(f"[{variant}] ep {epoch + 1:3d}/{cfg.epochs} loss {tot / n:.4f} acc {correct / n:.4f} | "
            f"val loss {vloss:.4f} acc {vm['accuracy']:.4f} f1 {vm['f1']:.4f}")
        if vm["f1"] > best:
            best, best_epoch, wait = vm["f1"], epoch + 1, 0
            torch.save(model.state_dict(), ckpt)
        else:
            wait += 1
            if wait >= cfg.patience:
                log(f"[{variant}] early stop at epoch {epoch + 1}")
                break
    train_time = time.time() - t0
    model.load_state_dict(torch.load(ckpt, map_location=device))

    # inference latency (batch of 1)
    model.eval()
    x1 = torch.zeros(1, 1, cfg.img_size, cfg.img_size, device=device)
    with torch.no_grad():
        for _ in range(5):
            model(x1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(30):
            model(x1)
        if device.type == "cuda":
            torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t) / 30 * 1000

    meta = dict(variant=variant, label=VARIANTS[variant]["label"], params=count_params(model),
                best_epoch=best_epoch, best_val_f1=best, train_time_s=train_time, latency_ms=latency_ms,
                device=str(device), history=history)
    (out_dir / f"{variant}_meta.json").write_text(json.dumps(meta, indent=2))
    return dict(model=model, meta=meta)


def load_variant(cfg, variant: str, out_dir: Path):
    device = get_device(cfg)
    model = build_model(cfg, variant).to(device)
    model.load_state_dict(torch.load(out_dir / f"{variant}.pt", map_location=device))
    model.eval()
    meta = json.loads((out_dir / f"{variant}_meta.json").read_text())
    return model, meta

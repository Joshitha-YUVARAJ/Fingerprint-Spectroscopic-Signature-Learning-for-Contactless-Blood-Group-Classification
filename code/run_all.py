"""End-to-end experiment pipeline.

    python run_all.py --data data/dataset_blood_group             # full study
    python run_all.py --quick                                      # 2-epoch smoke test
    python run_all.py --stages figures latex                       # re-render only

Stages: prepare -> baselines -> train -> evaluate -> figures -> latex
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from fssl import CLASSES  # noqa: E402
from fssl import figures as F  # noqa: E402
from fssl.baselines import extract_signatures, group_ablation, permutation_test, run_classical  # noqa: E402
from fssl.config import ABLATIONS, MAIN_COMPARISON, ROBUSTNESS_MODELS, VARIANTS, Config  # noqa: E402
from fssl.data import degraded_test_images, duplicate_report, load_cached, make_splits, read_image  # noqa: E402
from fssl.evaluate import core_metrics, full_report, mcnemar  # noqa: E402
from fssl.export_latex import export  # noqa: E402
from fssl.preprocessing import preprocess  # noqa: E402
from fssl.spectral import SpectralSignature  # noqa: E402

STAGES = ["prepare", "baselines", "train", "evaluate", "figures", "latex"]


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/dataset_blood_group")
    p.add_argument("--out", default="outputs/main")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--device")
    p.add_argument("--seed", type=int)
    p.add_argument("--variants", nargs="+", default=list(dict.fromkeys(MAIN_COMPARISON + ABLATIONS)))
    p.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    p.add_argument("--retrain", action="store_true", help="retrain even if a checkpoint exists")
    p.add_argument("--quick", action="store_true", help="smoke test: 2 epochs, few permutations")
    p.add_argument("--no-export", action="store_true", help="do not write into the paper folders")
    return p.parse_args()


def main():
    a = parse()
    cfg = Config(data_root=str((ROOT / a.data) if not Path(a.data).is_absolute() else a.data),
                 output_dir=str(ROOT / a.out), cache_dir=str(ROOT / "cache"))
    for k, v in dict(epochs=a.epochs, batch_size=a.batch_size, device=a.device, seed=a.seed).items():
        if v is not None:
            setattr(cfg, k, v)
    cfg.warmup_epochs = min(cfg.warmup_epochs, max(1, cfg.epochs // 5))
    if a.quick:
        cfg.epochs, cfg.permutations, cfg.bootstrap, cfg.patience = 2, 5, 50, 5
    out = Path(cfg.output_dir)
    figs = out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    cfg.save(out / "config.json")
    res_path = out / "results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}
    save = lambda: res_path.write_text(json.dumps(results, indent=1))

    # ------------------------------------------------------------------ prepare
    data = load_cached(cfg)
    X, Y, paths = data["images"], data["labels"], data["paths"]
    splits = make_splits(Y, data["hashes"], cfg)
    te = splits["test"]
    if "prepare" in a.stages:
        dup = duplicate_report(Y, data["hashes"])
        shapes = {}
        for p in paths[:: max(1, len(paths) // 200)]:
            s = "x".join(map(str, read_image(p).shape))
            shapes[s] = shapes.get(s, 0) + 1
        per = {c: {part: int((Y[idx] == k).sum()) for part, idx in splits.items()} for k, c in enumerate(CLASSES)}
        for k, c in enumerate(CLASSES):
            per[c]["total"] = int((Y == k).sum())
        h, w = map(int, max(shapes, key=shapes.get).split("x"))
        results["dataset"] = dict(n_images=int(len(Y)), dup=dup, per_class=per,
                                  split_sizes={k: int(len(v)) for k, v in splits.items()},
                                  raw_shape=f"{w}$\\times${h}")
        results["signature_dim"] = SpectralSignature(cfg.img_size).dim
        json.dump({k: v.tolist() for k, v in splits.items()}, open(out / "splits.json", "w"))
        log(f"[prepare] {len(Y)} images, splits { {k: len(v) for k, v in splits.items()} }, duplicates {dup}")
        save()

    # ------------------------------------------------------------------ baselines
    feats_path = out / "signatures.npy"
    if "baselines" in a.stages:
        feats = extract_signatures(X, cfg)
        np.save(feats_path, feats)
        cls = run_classical(feats, Y, X, splits, cfg.seed, log)
        results["baselines"] = {}
        probs = {}
        for k, v in cls.items():
            results["baselines"][k] = dict(label=v["label"], best_params=v["best_params"], time_s=v["time_s"],
                                           report=full_report(Y[te], v["prob"], cfg.bootstrap))
            probs[k] = v["prob"]
        np.savez(out / "baseline_probs.npz", **probs)
        results["permutation"] = permutation_test(feats, Y, splits, cfg.permutations, cfg.seed, log)
        results["sig_groups"] = group_ablation(feats, Y, splits, cfg, log)
        save()

    # ------------------------------------------------------------------ train
    from fssl.train import load_variant, predict, train_variant
    if "train" in a.stages:
        for v in a.variants:
            if (out / f"{v}.pt").exists() and (out / f"{v}_meta.json").exists() and not a.retrain:
                log(f"[train] {v}: checkpoint exists, skipping")
                continue
            train_variant(cfg, v, data, splits, out, log)

    # ------------------------------------------------------------------ evaluate
    if "evaluate" in a.stages:
        from fssl.train import get_device
        device = get_device(cfg)
        results["deep"], probs = {}, {}
        for v in a.variants:
            if not (out / f"{v}.pt").exists():
                continue
            model, meta = load_variant(cfg, v, out)
            keep = ("embedding", "attn") if v == "fssl_full" else ()
            pr = predict(model, X[te], cfg, device, keep=keep)
            probs[v] = pr["prob"]
            if v == "fssl_full":
                np.save(out / "test_embeddings.npy", pr["embedding"])
                if "attn" in pr:
                    np.save(out / "test_attention.npy", pr["attn"])
            m = {k: meta[k] for k in meta if k != "history"}
            results["deep"][v] = dict(label=VARIANTS[v]["label"], meta=m, report=full_report(Y[te], pr["prob"], cfg.bootstrap))
            log(f"[evaluate] {v}: {results['deep'][v]['report']['metrics']}")
        np.savez(out / "deep_probs.npz", **probs)

        results["robustness"] = {}
        for sev in cfg.robustness_levels:
            Xs = X[te] if sev == 0 else degraded_test_images(paths, te, sev, cfg.img_size, cfg.seed)
            for v in ROBUSTNESS_MODELS:
                if v in results["deep"]:
                    model, _ = load_variant(cfg, v, out)
                    p = predict(model, Xs, cfg, device)["prob"]
                    r = core_metrics(Y[te], p)
                    results["robustness"].setdefault(v, {})[str(sev)] = r
                    log(f"[robust] {v} severity {sev}: acc {r['accuracy']:.4f}")

        if "fssl_full" in probs:
            pf = probs["fssl_full"].argmax(1)
            results["mcnemar"] = {}
            if "spatial_only" in probs:
                results["mcnemar"]["spatial_only"] = mcnemar(Y[te], pf, probs["spatial_only"].argmax(1))
            bp = dict(np.load(out / "baseline_probs.npz")) if (out / "baseline_probs.npz").exists() else {}
            bp.update({k: probs[k] for k in MAIN_COMPARISON if k in probs and k != "fssl_full"})
            if bp:
                from sklearn.metrics import f1_score
                bk = max(bp, key=lambda k: f1_score(Y[te], bp[k].argmax(1), average="macro"))
                results["mcnemar"]["best_baseline"] = dict(name=bk, **mcnemar(Y[te], pf, bp[bk].argmax(1)))
            log(f"[evaluate] McNemar: {results['mcnemar']}")
        save()

    # ------------------------------------------------------------------ figures
    if "figures" in a.stages:
        F.architecture(figs)
        raw_by, prep_by = {}, {}
        for k, c in enumerate(CLASSES):
            i = int(np.flatnonzero(Y == k)[0])
            raw_by[c], prep_by[c] = read_image(paths[i]), X[i]
        F.samples(raw_by, prep_by, figs)
        from fssl.preprocessing import to_gray, trim_borders
        F.contactless_examples(trim_borders(to_gray(raw_by[CLASSES[0]])), list(cfg.robustness_levels), figs,
                               prep_fn=lambda im: preprocess(im, cfg.img_size))
        if feats_path.exists():
            F.class_signatures(np.load(feats_path), Y, cfg.n_radial, cfg.n_angular, figs)
        if "permutation" in results:
            F.permutation(results["permutation"], figs)
        if (out / "fssl_full_meta.json").exists():
            F.curves(json.loads((out / "fssl_full_meta.json").read_text())["history"], figs)
        dp = out / "deep_probs.npz"
        if dp.exists() and "fssl_full" in np.load(dp):
            pf = np.load(dp)["fssl_full"]
            F.confusion(results["deep"]["fssl_full"]["report"]["confusion"], figs)
            F.roc(Y[te], pf, figs)
            if (out / "test_embeddings.npy").exists():
                F.tsne(np.load(out / "test_embeddings.npy"), Y[te], figs, cfg.seed)
            if (out / "test_attention.npy").exists():
                att = np.load(out / "test_attention.npy")
                ims, maps, titles = [], [], []
                for k, c in enumerate(CLASSES):
                    ok = np.flatnonzero((Y[te] == k) & (pf.argmax(1) == k))
                    j = int(ok[0]) if len(ok) else int(np.flatnonzero(Y[te] == k)[0])
                    ims.append(X[te][j]), maps.append(att[j]), titles.append(c)
                F.attention_maps(ims, maps, titles, figs)
        if results.get("robustness"):
            F.robustness(results["robustness"], {k: VARIANTS[k]["label"] for k in results["robustness"]}, figs)
        if results.get("deep"):
            rows = [(results["deep"][k]["label"] if k != "fssl_full" else "FSSL-Net (full)",
                     results["deep"][k]["report"]["metrics"]["f1"], k == "fssl_full")
                    for k in ABLATIONS if k in results["deep"]]
            F.ablation(rows, figs)
        log(f"[figures] written to {figs}")

    # ------------------------------------------------------------------ latex
    if "latex" in a.stages and not a.no_export and results.get("dataset"):
        export(results, figs, ROOT.parent, log)
    log("done")


if __name__ == "__main__":
    main()

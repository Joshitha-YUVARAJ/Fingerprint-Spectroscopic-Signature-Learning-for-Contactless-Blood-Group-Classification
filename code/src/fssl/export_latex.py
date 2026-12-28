"""Write experiment results into both paper folders as LaTeX macros / table rows and
copy the figures, so the manuscripts always reflect the latest run."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from . import CLASSES
from .config import ABLATIONS, MAIN_COMPARISON, ROBUSTNESS_MODELS, VARIANTS

PAPER_DIRS = ["IEEE_Paper", "Springer_Paper"]
TBD = "\\tbd{}"  # red placeholder for values that need the deep-learning experiments

# Every macro the manuscripts use; anything not produced by the current run becomes \tbd.
EXPECTED_MACROS = """AccFull PrecFull RecFull FOneFull KappaFull MCCFull AUCFull AccCILow AccCIHigh FOneCILow
FOneCIHigh ParamsFull LatencyFull BestEpochFull TrainDevice AccABO FOneABO KappaABO AUCABO AccRh FOneRh KappaRh
AUCRh WorstClass WorstClassFOne BestClass BestClassFOne GainOverBest AccSpatial FOneSpatial ParamsSpatial
AccSpectral FOneSpectral ParamsSpectral AccResNet FOneResNet ParamsResNet AccMobileNet FOneMobileNet
ParamsMobileNet AccFixedGabor FOneFixedGabor AccConcat FOneConcat AccNoSupCon FOneNoSupCon RobMaxFull
RobDropFull RobMaxSpatial RobDropSpatial RobMaxSpectral RobDropSpectral McNemarSpatial McNemarBest""".split()


def pct(v, d=2):
    return f"{100 * v:.{d}f}"


def num(v, d=3):
    return f"{v:.{d}f}"


def _bold_best(rows, cols):
    """rows: list of lists of floats (None allowed). Return set of (i, j) maxima per column."""
    best = set()
    for j in cols:
        vals = [r[j] for r in rows if r[j] is not None]
        if vals:
            m = max(vals)
            best |= {(i, j) for i, r in enumerate(rows) if r[j] is not None and abs(r[j] - m) < 1e-12}
    return best


def build(results: dict) -> dict[str, str]:
    files, mac = {}, {}
    ds = results["dataset"]
    deep = results.get("deep", {})
    mac.update(NImages=ds["n_images"], NUnique=ds["dup"]["n_unique"], NDupGroups=ds["dup"]["n_dup_groups"],
               NDupImages=ds["dup"]["n_dup_images"], NConflict=ds["dup"]["n_label_conflict_groups"],
               NTrain=ds["split_sizes"]["train"], NVal=ds["split_sizes"]["val"], NTest=ds["split_sizes"]["test"],
               ImgShape=ds["raw_shape"], SigDim=results["signature_dim"])

    # ---------------- dataset table
    rows = []
    for c in CLASSES:
        s = ds["per_class"][c]
        rows.append(f"{c} & {s['total']} & {s['train']} & {s['val']} & {s['test']} \\\\")
    t = ds["split_sizes"]
    rows.append("\\midrule")
    rows.append(f"Total & {ds['n_images']} & {t['train']} & {t['val']} & {t['test']} \\\\")
    files["tab_dataset_rows.tex"] = "\n".join(rows)

    # ---------------- main comparison
    entries = []
    for k, b in results["baselines"].items():
        short = b["label"].replace(" (spectroscopic signature)", "").replace(" raw pixels", "")
        entries.append((short, "Signature" if k.endswith("_sig") else "Pixels", b["report"]["metrics"], k))
    for k in MAIN_COMPARISON:
        inp = "Image + spectrum" if k == "fssl_full" else ("Spectrum" if k == "spectral_only" else "Image")
        m = deep[k]["report"]["metrics"] if k in deep else None
        entries.append((VARIANTS[k]["label"], inp, m, k))
    keys = ["accuracy", "precision", "recall", "f1", "kappa", "mcc", "auc"]
    vals = [[e[2][m] if e[2] else None for m in keys] for e in entries]
    best = _bold_best(vals, range(len(keys)))
    lines = []
    for i, (lab, inp, m, k) in enumerate(entries):
        cells = []
        for j, key in enumerate(keys):
            if m is None:
                cells.append(TBD)
                continue
            s = pct(m[key]) if key in ("accuracy", "precision", "recall", "f1") else num(m[key])
            cells.append(f"\\textbf{{{s}}}" if (i, j) in best else s)
        if k == "fssl_full":
            lines.append("\\midrule")
        lines.append(f"{lab} & {inp} & " + " & ".join(cells) + " \\\\")
    files["tab_main_rows.tex"] = "\n".join(lines)

    full = deep.get("fssl_full")
    if full:
        m, ci = full["report"]["metrics"], full["report"]["ci"]
        mac.update(AccFull=pct(m["accuracy"]), PrecFull=pct(m["precision"]), RecFull=pct(m["recall"]),
                   FOneFull=pct(m["f1"]), KappaFull=num(m["kappa"]), MCCFull=num(m["mcc"]), AUCFull=num(m["auc"]),
                   AccCILow=pct(ci["accuracy_ci"][0]), AccCIHigh=pct(ci["accuracy_ci"][1]),
                   FOneCILow=pct(ci["f1_ci"][0]), FOneCIHigh=pct(ci["f1_ci"][1]),
                   ParamsFull=f"{full['meta']['params'] / 1e6:.2f}", LatencyFull=f"{full['meta']['latency_ms']:.1f}",
                   BestEpochFull=full["meta"]["best_epoch"], TrainDevice=full["meta"]["device"].upper(),
                   AccABO=pct(full["report"]["abo"]["accuracy"]), FOneABO=pct(full["report"]["abo"]["f1"]),
                   KappaABO=num(full["report"]["abo"]["kappa"]), AUCABO=num(full["report"]["abo"]["auc"]),
                   AccRh=pct(full["report"]["rh"]["accuracy"]), FOneRh=pct(full["report"]["rh"]["f1"]),
                   KappaRh=num(full["report"]["rh"]["kappa"]), AUCRh=num(full["report"]["rh"]["auc"]))
        pc = full["report"]["per_class"]
        files["tab_perclass_rows.tex"] = "\n".join(
            f"{r['cls']} & {pct(r['precision'])} & {pct(r['recall'])} & {pct(r['specificity'])} & "
            f"{pct(r['f1'])} & {num(r['auc'])} & {r['support']} \\\\" for r in pc)
        worst = min(pc, key=lambda r: r["f1"])
        bestc = max(pc, key=lambda r: r["f1"])
        mac.update(WorstClass=worst["cls"], WorstClassFOne=pct(worst["f1"]),
                   BestClass=bestc["cls"], BestClassFOne=pct(bestc["f1"]))
        rep8 = full["report"]["metrics"]
        files["tab_marginal_rows.tex"] = "\n".join([
            f"Blood group (8 classes) & {pct(rep8['accuracy'])} & {pct(rep8['f1'])} & {num(rep8['kappa'])} & {num(rep8['auc'])} \\\\",
            f"ABO type (4 classes) & {pct(full['report']['abo']['accuracy'])} & {pct(full['report']['abo']['f1'])} & "
            f"{num(full['report']['abo']['kappa'])} & {num(full['report']['abo']['auc'])} \\\\",
            f"Rh factor (2 classes) & {pct(full['report']['rh']['accuracy'])} & {pct(full['report']['rh']['f1'])} & "
            f"{num(full['report']['rh']['kappa'])} & {num(full['report']['rh']['auc'])} \\\\"])

    else:
        files["tab_perclass_rows.tex"] = "\n".join(f"{c} & " + " & ".join([TBD] * 6) + " \\\\" for c in CLASSES)
        files["tab_marginal_rows.tex"] = "\n".join(
            f"{t} & " + " & ".join([TBD] * 4) + " \\\\"
            for t in ("Blood group (8 classes)", "ABO type (4 classes)", "Rh factor (2 classes)"))

    # best competing method
    comp = {k: v["report"]["metrics"] for k, v in results["baselines"].items()}
    comp.update({k: deep[k]["report"]["metrics"] for k in MAIN_COMPARISON
                 if k in deep and k != "fssl_full"})
    if comp:
        bk = max(comp, key=lambda k: comp[k]["f1"])
        blabel = results["baselines"][bk]["label"] if bk in results["baselines"] else deep[bk]["label"]
        mac.update(BestBaseline=blabel, AccBestBaseline=pct(comp[bk]["accuracy"]), FOneBestBaseline=pct(comp[bk]["f1"]))
        if full:
            mac["GainOverBest"] = f"{100 * (full['report']['metrics']['f1'] - comp[bk]['f1']):+.2f}"
    for k, name in [("svm_sig", "SVMSig"), ("svm_pix", "SVMPix"), ("rf_sig", "RFSig"), ("lr_sig", "LRSig"),
                    ("knn_sig", "KNNSig")]:
        if k in results["baselines"]:
            mac[f"Acc{name}"] = pct(results["baselines"][k]["report"]["metrics"]["accuracy"])
            mac[f"FOne{name}"] = pct(results["baselines"][k]["report"]["metrics"]["f1"])
            mac[f"AUC{name}"] = num(results["baselines"][k]["report"]["metrics"]["auc"])
            mac[f"Kappa{name}"] = num(results["baselines"][k]["report"]["metrics"]["kappa"])
    for k, name in [("spatial_only", "Spatial"), ("spectral_only", "Spectral"), ("resnet18", "ResNet"),
                    ("mobilenetv3", "MobileNet"), ("fixed_gabor", "FixedGabor"), ("concat_fusion", "Concat"),
                    ("no_supcon", "NoSupCon")]:
        if k in deep:
            mm = deep[k]["report"]["metrics"]
            mac[f"Acc{name}"], mac[f"FOne{name}"] = pct(mm["accuracy"]), pct(mm["f1"])
            mac[f"Params{name}"] = f"{deep[k]['meta']['params'] / 1e6:.2f}"

    # ---------------- ablation
    if full:
        f_full = full["report"]["metrics"]["f1"]
        lines = []
        for k in ABLATIONS:
            if k not in deep:
                continue
            d = deep[k]
            mm = d["report"]["metrics"]
            delta = "--" if k == "fssl_full" else f"{100 * (mm['f1'] - f_full):+.2f}"
            lab = d["label"] if k != "fssl_full" else "FSSL-Net (full model)"
            lines.append(f"{lab} & {pct(mm['accuracy'])} & {pct(mm['f1'])} & {delta} & "
                         f"{d['meta']['params'] / 1e6:.2f} \\\\")
        files["tab_ablation_rows.tex"] = "\n".join(lines)
    else:
        files["tab_ablation_rows.tex"] = "\n".join(
            ("FSSL-Net (full model)" if k == "fssl_full" else VARIANTS[k]["label"]) + " & "
            + " & ".join([TBD, TBD, "--" if k == "fssl_full" else TBD, TBD]) + " \\\\" for k in ABLATIONS)

    # ---------------- robustness
    rob = results.get("robustness", {})
    if rob:
        lv = sorted({int(s) for v in rob.values() for s in v})
        lines = []
        for k in ROBUSTNESS_MODELS:
            if k in rob:
                accs = [rob[k][str(s)]["accuracy"] for s in lv]
                drop = accs[0] - accs[-1]
                lines.append(f"{VARIANTS[k]['label']} & " + " & ".join(pct(a) for a in accs) + f" & {pct(drop)} \\\\")
        files["tab_robust_rows.tex"] = "\n".join(lines)
        for k, name in [("fssl_full", "Full"), ("spatial_only", "Spatial"), ("spectral_only", "Spectral")]:
            if k in rob:
                a0, a4 = rob[k][str(lv[0])]["accuracy"], rob[k][str(lv[-1])]["accuracy"]
                mac[f"RobMax{name}"] = pct(a4)
                mac[f"RobDrop{name}"] = pct(a0 - a4)
    else:
        files["tab_robust_rows.tex"] = "\n".join(
            VARIANTS[k]["label"] + " & " + " & ".join([TBD] * 6) + " \\\\" for k in ROBUSTNESS_MODELS)

    # ---------------- signature feature-group analysis
    sg = results.get("sig_groups")
    if sg:
        files["tab_siggroups_rows.tex"] = "\n".join(
            ("\\midrule\n" if k == "All except angular" else "") +
            f"{k} & {v['dim']} & {pct(v['accuracy'])} & {pct(v['f1'])} \\\\" for k, v in sg.items())
        short = {"Radial spectrum": "Radial", "Angular spectrum": "Angular", "Spectral descriptors": "Descr",
                 "Gabor energies": "Gabor", "Wavelet energies": "Wavelet", "All except angular": "NoAngular",
                 "Full signature": "AllSig"}
        for k, v in sg.items():
            mac[f"SG{short[k]}Acc"] = pct(v["accuracy"])

    # ---------------- statistical tests
    perm = results.get("permutation")
    if perm:
        mac.update(PermTrue=pct(perm["true_acc"]), PermNullMean=pct(perm["null_mean"]),
                   PermNullStd=pct(perm["null_std"]), PermNullMax=pct(perm["null_max"]),
                   PermP=f"{perm['p_value']:.3f}", PermN=perm["n_perm"])
    mc = results.get("mcnemar", {})
    for k, name in [("spatial_only", "Spatial"), ("best_baseline", "Best")]:
        if k in mc:
            p = mc[k]["p"]
            mac[f"McNemar{name}"] = "<0.001" if p < 1e-3 else f"{p:.3f}"

    for k in EXPECTED_MACROS:
        mac.setdefault(k, TBD)

    head = ["% Auto-generated by fssl.export_latex -- do not edit by hand.",
            "\\providecommand{\\tbd}{\\textcolor{red}{\\textbf{TBD}}}"]
    for k, v in sorted(mac.items()):
        head.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    files["results.tex"] = "\n".join(head)
    return files


def export(results: dict, fig_dir: Path, project_root: Path, log=print) -> None:
    files = build(results)
    for pd in PAPER_DIRS:
        gen = project_root / pd / "generated"
        figs = project_root / pd / "figures"
        gen.mkdir(parents=True, exist_ok=True)
        figs.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (gen / name).write_text(text + "\n", encoding="utf-8")
        for f in fig_dir.glob("*.pdf"):
            shutil.copy2(f, figs / f.name)
        (gen / "results.json").write_text(json.dumps(results.get("summary", {}), indent=2))
        log(f"[latex] wrote {len(files)} files to {gen} and figures to {figs}")

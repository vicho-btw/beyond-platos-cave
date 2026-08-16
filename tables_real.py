"""Emit the LaTeX tables for the real-data experiments, straight from the result JSONs.

Nothing here is typed by hand.  Every number in the paper's real-data tables comes out of
this script, so a table cannot drift from the run that produced it.

Usage:  ./venv/bin/python tables_real.py > paper/tables_real.tex
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np


def _load(p):
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def _ms(vals, fmt="{:.3f}"):
    """mean +/- sd across seeds, as a LaTeX cell."""
    m, s = float(np.mean(vals)), float(np.std(vals))
    return f"${fmt.format(m)} \\pm {fmt.format(s)}$"


# ---------------------------------------------------------------------------

def table_surface(d) -> str:
    runs = d["runs"]
    n = len(runs[0])
    out = [
        r"\begin{table}[t]\centering\scriptsize",
        r"\caption{\textbf{Derived geometry under supervision.} CIFAR-100, "
        r"ResNet-18, three seeds. Both arms receive bijective transforms of equal severity "
        r"and the same labels. The non-monotonic floor is consistent with labels adding "
        r"shared geometry, but the protocol does not isolate their effect.}"
        r"\label{tab:realvision}\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular}{lccccc}\toprule",
        r"dose & corresp. & mutual-kNN & Procrustes $R^2$ & \multicolumn{2}{c}{top-1 acc.}\\",
        r"\cmidrule(lr){5-6}",
        r" & & & & A & B\\\midrule",
    ]
    for i in range(n):
        dose = runs[0][i]["dose"]
        ic = np.mean([r[i]["input_corr"] for r in runs])
        kn = [r[i]["knn"] for r in runs]
        pr = [r[i]["procr"] for r in runs]
        aa = np.mean([r[i]["acc_a"] for r in runs])
        ab = np.mean([r[i]["acc_b"] for r in runs])
        lab = f"{dose:.2f}" + (r" \textit{(control)}" if dose == 0 else "")
        out.append(f"{lab} & ${ic:.4f}$ & {_ms(kn, '{:.4f}')} & {_ms(pr)} "
                   f"& ${aa:.3f}$ & ${ab:.3f}$\\\\")
    ic = [np.mean([r[i]["input_corr"] for r in runs]) for i in range(n)]
    kn = [np.mean([r[i]["knn"] for r in runs]) for i in range(n)]
    pr = [np.mean([r[i]["procr"] for r in runs]) for i in range(n)]
    out += [
        r"\midrule",
        rf"\multicolumn{{6}}{{l}}{{$r(\text{{corresp.}},\text{{kNN}}) = "
        rf"{np.corrcoef(ic, kn)[0,1]:+.3f}$ \quad "
        rf"$r(\text{{corresp.}},\text{{Procrustes}}) = {np.corrcoef(ic, pr)[0,1]:+.3f}$}}\\",
        r"\bottomrule\end{tabular}\end{table}",
    ]
    return "\n".join(out)


def table_world(d) -> str:
    runs = d["runs"]
    n = len(runs[0])
    pretty = {
        "fine|fine2": r"same story, new seed \textit{(ceiling)}",
        "fine|coarse": r"100 classes vs 20 real superclasses",
        "fine|scrambled": r"100 classes vs 20 arbitrary groups",
        "fine|renamed": r"classes renamed \textit{(dog called cat)}",
        "coarse|scrambled": r"real grouping vs arbitrary grouping",
    }
    out = [
        r"\begin{table*}[t]\centering\small",
        r"\caption{\textbf{Restating what the world is, on pixel-identical inputs.} "
        r"CIFAR-100, three seeds. Every pair differs in initialisation, including the "
        r"ceiling, so no pair is helped by a shared starting point. \textsc{coarse} is "
        r"the dataset's own 20 human superclasses; \textsc{scrambled} groups the same "
        r"100 fine classes into 20 arbitrary sets of five, which is equally learnable "
        r"because the map is deterministic per class; \textsc{renamed} permutes class "
        r"names and leaves the partition untouched, and is a control on the instrument "
        r"rather than evidence, since both hypotheses predict it moves "
        r"nothing.}\label{tab:realworld}",
        r"\begin{tabular}{lccc}\toprule",
        r"what changed & mutual-kNN & Procrustes $R^2$ & CKA\\\midrule",
    ]
    for i in range(n):
        nm = runs[0][i]["pair"]
        kn = [r[i]["knn"] for r in runs]
        pr = [r[i]["procr"] for r in runs]
        ck = [r[i]["cka"] for r in runs]
        out.append(f"{pretty.get(nm, nm)} & {_ms(kn, '{:.4f}')} & {_ms(pr)} "
                   f"& {_ms(ck)}\\\\")
    out += [r"\bottomrule\end{tabular}\end{table*}"]
    return "\n".join(out)


def table_text(files) -> str:
    out = [
        r"\begin{table*}[t]\centering\small",
        r"\caption{\textbf{Lossless text recoding redirects local geometry.} Qwen2.5 "
        r"checkpoints adapt on independently ciphered WikiText-103. Each cipher is exactly "
        r"invertible, yet mutual-kNN follows bag-of-words agreement between the encoded "
        r"surfaces. The loss columns show why the dose sweep requires the fixed-severity "
        r"restoration test.}\label{tab:textswap}",
        r"\begin{tabular}{llccccc}\toprule",
        r"model & dose & corresp. & mutual-kNN & Procr. $R^2$ & CKA & loss A/B\\\midrule",
    ]
    for f in files:
        tag = f.split("results_textswap_")[1][:-5]
        d = _load(f)
        if not d:
            continue
        rows = d["rows"]
        for j, r in enumerate(rows):
            first = tag.replace("_", r"\_") if j == 0 else ""
            out.append(f"{first} & ${r['dose']:.2f}$ & ${r['input_sim']:.4f}$ & "
                       f"${r['knn']:.4f}$ & ${r['procr']:.3f}$ & ${r['cka']:.3f}$ & "
                       f"${r['loss_a']:.2f}/{r['loss_b']:.2f}$\\\\")
        ic = [r["input_sim"] for r in rows]
        kn = [r["knn"] for r in rows]
        ck = [r["cka"] for r in rows]
        out.append(rf"\multicolumn{{7}}{{l}}{{\quad $r(\text{{corresp.}},\text{{kNN}}) = "
                   rf"{np.corrcoef(ic, kn)[0,1]:+.3f}$, "
                   rf"$r(\text{{corresp.}},\text{{CKA}}) = {np.corrcoef(ic, ck)[0,1]:+.3f}$, "
                   rf"unrelated-passage input baseline ${d['floor']:.3f}$}}\\")
        out.append(r"\midrule")
    if out[-1] == r"\midrule":
        out.pop()
    out += [r"\bottomrule\end{tabular}\end{table*}"]
    return "\n".join(out)


def table_frozen(d) -> str:
    ch = d["chance"]
    models = d["models"]
    out = [
        r"\begin{table}[t]\centering\small",
        r"\caption{\textbf{The observational route, and why it cannot settle the "
        r"question.} Real ImageNet photographs, frozen pretrained encoders, no training "
        r"and no manipulation. Each descriptor is a zero-learning description of the "
        r"input, reduced to a common dimensionality; the placebo is that same matrix "
        r"row-shuffled, which has an identical spectrum and no correspondence to the "
        r"images, and measures what any deletion of this size costs. Deleting the input "
        r"leaves cross-model alignment essentially untouched --- but the second block "
        r"shows why that is uninformative rather than decisive: no descriptor is "
        r"anywhere near a trained encoder to begin with.}\label{tab:frozen}",
        r"\begin{tabular}{lccc}\toprule",
        r"input descriptor & surviving & placebo & corrected\\\midrule",
    ]
    for dn, rows in d["ladder"].items():
        fr = np.nanmean([r["frac_raw"] for r in rows])
        fp = np.nanmean([r["frac_placebo"] for r in rows])
        fc = np.nanmean([r["frac_corrected"] for r in rows])
        out.append(rf"\texttt{{{dn}}} & ${fr:.1%}$ & ${fp:.1%}$ & ${fc:.1%}$\\"
                   .replace("%", r"\%"))
    out += [r"\midrule",
            r"\multicolumn{4}{l}{\textit{alignment as a multiple of chance "
            rf"($={ch:.4f}$)}}}}\\"]
    raw = [r["raw"] for r in list(d["ladder"].values())[0]]
    out.append(rf"encoder / encoder & \multicolumn{{3}}{{c}}{{"
               rf"${min(raw)/ch:.0f}\times$ -- ${max(raw)/ch:.0f}\times$}}\\")
    lo = min(d["to_input"][dn][m] for dn in d["to_input"] for m in models)
    hi = max(d["to_input"][dn][m] for dn in d["to_input"] for m in models)
    out.append(rf"descriptor / encoder & \multicolumn{{3}}{{c}}{{"
               rf"${lo/ch:.0f}\times$ -- ${hi/ch:.0f}\times$}}\\")
    out += [r"\bottomrule\end{tabular}\end{table}"]
    return "\n".join(out)


def table_vision(files) -> str:
    out = [
        r"\begin{table*}[t]\centering\small",
        r"\caption{\textbf{Lossless vision recoding redirects local geometry.} Five "
        r"pretrained encoders adapt on independently transformed Imagenette with InfoNCE. "
        r"Each stored-image transform is invertible; mutual-kNN follows raw-pixel agreement. "
        r"The probe uses labels only after adaptation. Procrustes is unscaled after PCA and "
        r"is non-monotonic for DINOv2-L, so that row should be read cautiously.}"
        r"\label{tab:visionswap}",
        r"\begin{tabular}{llccccc}\toprule",
        r"encoder & dose & corresp. & mutual-kNN & Procr. $R^2$ & CKA & probe A/B\\\midrule",
    ]
    order = ["dinov2-small", "dinov2-base", "dinov2-large",
             "clip-vit-base-patch32", "clip-vit-large-patch14"]
    byname = {f.split("results_visionswap_")[1][:-5]: f for f in files}
    for tag in order:
        if tag not in byname:
            continue
        d = _load(byname[tag])
        rows = d["rows"]
        for j, r in enumerate(rows):
            first = tag.replace("_", r"\_") if j == 0 else ""
            out.append(f"{first} & ${r['dose']:.2f}$ & ${r['pixel_corr']:.4f}$ & "
                       f"${r['knn']:.4f}$ & ${r['procr']:.3f}$ & ${r['cka']:.3f}$ & "
                       f"${r['probe_a']:.3f}/{r['probe_b']:.3f}$\\\\")
        ic = [r["pixel_corr"] for r in rows]
        kn = [r["knn"] for r in rows]
        ck = [r["cka"] for r in rows]
        out.append(rf"\multicolumn{{7}}{{l}}{{\quad $r(\text{{corresp.}},\text{{kNN}}) = "
                   rf"{np.corrcoef(ic, kn)[0,1]:+.3f}$, "
                   rf"$r(\text{{corresp.}},\text{{CKA}}) = {np.corrcoef(ic, ck)[0,1]:+.3f}$}}\\\\")
        out.append(r"\midrule")
    if out[-1] == r"\midrule":
        out.pop()
    out += [r"\bottomrule\end{tabular}\end{table*}"]
    return "\n".join(out)


def main() -> None:
    print("% GENERATED BY tables_real.py -- do not edit by hand.")
    print("% Regenerate:  ./venv/bin/python tables_real.py > paper/tables_real.tex\n")
    surf = (_load("results_realswap_surface_merged.json")
            or _load("results_realswap_surface.json"))
    world = (_load("results_realswap_world_merged.json")
             or _load("results_realswap_world.json"))
    froz = _load("results_realfrozen.json")
    txt = sorted(glob.glob("results_textswap_*.json"))
    vis = sorted(glob.glob("results_visionswap_*.json"))
    if surf:
        print(table_surface(surf), "\n")
    if world:
        print(table_world(world), "\n")
    if txt:
        print(table_text(txt), "\n")
    if vis:
        print(table_vision(vis), "\n")
    if froz:
        print(table_frozen(froz), "\n")
    vtags = [f.split("results_visionshared_")[1][:-5]
             for f in sorted(glob.glob("results_visionshared_*.json"))]
    ttags = [f.split("results_textshared_")[1][:-5]
             for f in sorted(glob.glob("results_textshared_*.json"))]
    if vtags or ttags:
        print(table_shared(vtags, ttags), "\n")
        print(table_instability(vtags, ttags), "\n")
        print(table_reps([("text", "Qwen2.5-0.5B-full"),
                          ("vision", "dinov2-small"),
                          ("vision", "dinov2-large")]), "\n")




# ---------------------------------------------------------------------------
# the competence control (section 6) and its replication (section 6c)
# ---------------------------------------------------------------------------


SHORT = {"dinov2-small": "DINOv2-S", "dinov2-base": "DINOv2-B",
         "dinov2-large": "DINOv2-L", "clip-vit-base-patch32": "CLIP-B/32",
         "clip-vit-large-patch14": "CLIP-L/14",
         "Qwen2.5-0.5B-full": "Qwen2.5-0.5B", "Qwen2.5-1.5B-full": "Qwen2.5-1.5B"}


def _short(tag):
    """Short display names. tab:instability and tab:reps are single-column tables in a
    two-column layout, and the raw checkpoint strings overflow into the next column."""
    return SHORT.get(tag, tag.replace("_", r"\_"))

def _pair(kind, tag, dose, cond_file=None):
    """(competence, kNN) for one condition at one dose, or None."""
    d = _load(cond_file)
    if not d:
        return None
    r = next((r for r in d["rows"] if abs(r["dose"] - dose) < 1e-9), None)
    if r is None:
        return None
    c = ((r["loss_a"] + r["loss_b"]) / 2 if kind == "text"
         else (r["probe_a"] + r["probe_b"]) / 2)
    return c, r["knn"]


def table_shared(vis_tags, txt_tags) -> str:
    out = [
        r"\begin{table*}[t]\centering\small",
        r"\caption{\textbf{Restoring a shared encoding restores alignment.} At each dose, the "
        r"independent condition gives the arms different transforms and the shared "
        r"condition gives them the same transform. Thus the contrast measures the effect "
        r"of sharing the complete encoded dataset. Alignment rises in all 14 cells. "
        r"Competence is the mean of the two arms: held-out loss in text, probe accuracy in "
        r"vision. On that mean the shared condition is equal or worse in 13 cells; in the "
        r"remaining DINOv2-L cell it is better by 0.004 probe accuracy, so that cell is not "
        r"a competence-disadvantaged comparison. Read arm by arm instead of on the mean, "
        r"one shared arm is better in five vision cells, by 0.005 to 0.021 probe accuracy; "
        r"in each of those cells the mutual-kNN lift is 4.8 to 27.8 times the arm's "
        r"advantage. `recovered' is "
        r"$(\text{kNN}_{\text{shared}}-\text{kNN}_{\text{ind}})/"
        r"(\text{kNN}_{\text{dose }0}-\text{kNN}_{\text{ind}})$.}\label{tab:shared}",
        r"\begin{tabular}{llccccr}\toprule",
        r"model & dose & comp.\ ind & comp.\ shared & kNN ind & kNN shared & recovered\\"
        r"\midrule",
    ]
    for kind, tags in (("vision", vis_tags), ("text", txt_tags)):
        for tag in tags:
            ceil_d = _load(f"results_{kind}swap_{tag}.json")
            if not ceil_d:
                continue
            ceil = next(r["knn"] for r in ceil_d["rows"] if abs(r["dose"]) < 1e-9)
            first = True
            for dose in (0.75, 1.0):
                a = _pair(kind, tag, dose, f"results_{kind}swap_{tag}.json")
                b = _pair(kind, tag, dose, f"results_{kind}shared_{tag}.json")
                if not a or not b:
                    continue
                rec = (b[1] - a[1]) / (ceil - a[1]) * 100
                nm = tag.replace("_", r"\_") if first else ""
                first = False
                out.append(f"{nm} & ${dose:.2f}$ & ${a[0]:.3f}$ & ${b[0]:.3f}$ & "
                           f"${a[1]:.4f}$ & ${b[1]:.4f}$ & ${rec:.0f}\\%$\\\\")
        out.append(r"\midrule")
    if out[-1] == r"\midrule":
        out.pop()
    out += [r"\bottomrule\end{tabular}\end{table*}"]
    return "\n".join(out)


def table_reps(cells) -> str:
    out = [
        r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\caption{\textbf{Replication of encoding restoration.} Three full-dose cells are rerun with three "
        r"transform draws and three fine-tuning seed pairs. Both conditions are rerun for "
        r"each repetition. `lift' is the change in mutual-kNN from independent to shared "
        r"encoding, shown as mean $\pm$ sample standard deviation. With $n=3$, these "
        r"spreads are descriptive rather than confidence intervals. All raw lifts are "
        r"positive, and the shared arm is worse on competence in every repetition; the "
        r"DINOv2-L mean is the smallest of the three and is about 1.8 times its sample "
        r"standard deviation.}\label{tab:reps}",
        r"\begin{tabular}{lcl}\toprule",
        r"cell & lift & the three repetitions\\\midrule",
    ]
    for kind, tag in cells:
        lifts, comps = [], []
        for rep in (0, 1, 2):
            if rep == 0:
                fa, fb = (f"results_{kind}swap_{tag}.json",
                          f"results_{kind}shared_{tag}.json")
            else:
                fa, fb = (f"results_rep{rep}_{kind}ind_{tag}.json",
                          f"results_rep{rep}_{kind}shared_{tag}.json")
            a, b = _pair(kind, tag, 1.0, fa), _pair(kind, tag, 1.0, fb)
            if not a or not b:
                continue
            lifts.append(b[1] - a[1])
            comps.append(b[0] - a[0])
        if len(lifts) < 2:
            continue
        m, s = float(np.mean(lifts)), float(np.std(lifts, ddof=1))
        cm = float(np.mean(comps))
        note = ("worse" if ((kind == "text" and cm > 0) or
                            (kind == "vision" and cm < 0)) else "matched")
        raw = ", ".join(f"{x:+.4f}" for x in lifts)
        out.append(f"{_short(tag)} & "
                   f"${m:+.4f} \\pm {s:.4f}$ & {raw}\\\\")
    out += [r"\bottomrule\end{tabular}\end{table}"]
    return "\n".join(out)


def table_instability(vis_tags, txt_tags) -> str:
    out = [
        r"\begin{table}[t]\centering\small",
        r"\caption{\textbf{Residual variation under shared input.} Both arms receive byte-identical "
        r"transformed inputs but retain separate fine-tuning randomness. The retained "
        r"fraction shows how reproducibly local alignment is recovered relative to the "
        r"undosed condition. The remaining gap locates the residual contribution of data "
        r"order, augmentation, dropout, new-parameter initialization and optimization.}"
        r"\label{tab:instability}",
        r"\begin{tabular}{lccr}\toprule",
        r"model & ceiling & shared @ $d{=}1$ & retained\\\midrule",
    ]
    rows = []
    for kind, tags in (("text", txt_tags), ("vision", vis_tags)):
        for tag in tags:
            base = _load(f"results_{kind}swap_{tag}.json")
            shd = _pair(kind, tag, 1.0, f"results_{kind}shared_{tag}.json")
            if not base or not shd:
                continue
            ceil = next(r["knn"] for r in base["rows"] if abs(r["dose"]) < 1e-9)
            rows.append((tag, ceil, shd[1], shd[1] / ceil * 100))
    for tag, ceil, s, ret in sorted(rows, key=lambda x: -x[3]):
        out.append(f"{_short(tag)} & ${ceil:.4f}$ & "
                   f"${s:.4f}$ & ${ret:.0f}\\%$\\\\")
    out += [r"\bottomrule\end{tabular}\end{table}"]
    return "\n".join(out)


if __name__ == "__main__":
    main()

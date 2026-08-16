"""Read the step-zero baselines against the trained cells and report the comparison.

Prints a readable analysis and emits paper/tab_step0.tex.

The three quantities, per cell:

    K0     frozen checkpoint, the two arms' independent encodings
    Kind   after 300 steps, independent encodings          (the main sweep)
    Kshr   after 300 steps, one shared encoding            (the competence control)

K0 is the number the paper was missing.  A gap between the arms exists at step zero
whatever training does, because a fixed function handed different inputs returns different
outputs, so the shared-versus-independent contrast cannot on its own be read as evidence
about learning.  What can be read that way is Kind - K0: whether 300 steps of adaptation
widen the divergence the encoding creates, hold it, or close it.

In the shared condition at step zero both arms are the same function at the same point, so
their step-zero alignment is 1.0 by construction.  We measure it anyway as a determinism
check; 1 - Kshr is then the cost adaptation imposes on two models handed identical input,
which is the instability floor arrived at by a second route.

The same three quantities are reported for CKA and Procrustes.  Section 5.3 of the paper
observes that global structure survives a recoding that local neighbourhood identity does
not, and treats that as a fact about what learning preserves.  The frozen arm decides
between two readings of it.  If frozen CKA is also high, the durability of global structure
is a property of the forward pass -- a fixed encoder handed a scrambled image still returns
a similarly-shaped cloud -- and nothing about learning is required to explain it.  If frozen
CKA collapses while trained CKA holds, the survival is something adaptation achieves.  The
CKA_ind - CKA_0 column is the whole of that argument.
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, "paper")

# trained-cell file -> the step-zero file that is its baseline.  At step zero LoRA's B
# matrix is zero and full fine-tuning has not moved a weight, so both modes of a checkpoint
# share one baseline.
TEXT = [("Qwen2.5-0.5B-full", "Qwen2.5-0.5B"),
        ("Qwen2.5-0.5B-lora", "Qwen2.5-0.5B"),
        ("Qwen2.5-1.5B-full", "Qwen2.5-1.5B"),
        ("Qwen2.5-7B-lora",   "Qwen2.5-7B")]
VISION = ["dinov2-small", "dinov2-base", "dinov2-large",
          "clip-vit-base-patch32", "clip-vit-large-patch14"]

SHORT = {"Qwen2.5-0.5B-full": "Qwen2.5-0.5B full", "Qwen2.5-0.5B-lora": "Qwen2.5-0.5B LoRA",
         "Qwen2.5-1.5B-full": "Qwen2.5-1.5B full", "Qwen2.5-7B-lora": "Qwen2.5-7B LoRA",
         "dinov2-small": "DINOv2-S", "dinov2-base": "DINOv2-B", "dinov2-large": "DINOv2-L",
         "clip-vit-base-patch32": "CLIP-B/32", "clip-vit-large-patch14": "CLIP-L/14"}

# the three similarity measures, in the order the paper discusses them
METRICS = [("knn", "mutual-kNN"), ("cka", "CKA"), ("procr", "Procrustes")]


def load(path: str):
    p = os.path.join(HERE, path)
    return json.load(open(p)) if os.path.exists(p) else None


def rows(d, shared=None):
    if d is None:
        return {}
    out = {}
    for r in d["rows"]:
        if shared is not None and bool(r.get("shared", False)) != shared:
            continue
        out[round(float(r["dose"]), 2)] = r
    return out


def cells():
    """(arm, trained-tag, step0 rows, trained rows, shared rows)."""
    got = []
    for tag, base in TEXT:
        z = rows(load(f"results_step0_text_{base}.json"), shared=False)
        t = rows(load(f"results_textswap_{tag}.json"))
        s = rows(load(f"results_textshared_{tag}.json"))
        if z and t:
            got.append(("text", tag, z, t, s))
    for tag in VISION:
        z = rows(load(f"results_step0_vision_{tag}.json"), shared=False)
        t = rows(load(f"results_visionswap_{tag}.json"))
        s = rows(load(f"results_visionshared_{tag}.json"))
        if z and t:
            got.append(("vision", tag, z, t, s))
    return got


def input_key(arm):
    return "input_sim" if arm == "text" else "pixel_corr"


def _corr(xs, ys):
    """Pearson r, or nan when a series is constant (which happens if a run is partial)."""
    if len(xs) < 3 or np.std(xs) == 0 or np.std(ys) == 0:
        return float("nan")
    return float(np.corrcoef(xs, ys)[0, 1])


def main() -> None:
    got = cells()
    if not got:
        raise SystemExit("no step-zero result files found -- pull them from the bucket first")

    # ---- determinism check on the shared step-zero rows ----------------------------
    print("=" * 78)
    print("DETERMINISM CHECK  (shared arms, frozen checkpoint: must be exactly 1.0)")
    print("=" * 78)
    for f in sorted(glob.glob(os.path.join(HERE, "results_step0_*.json"))):
        d = json.load(open(f))
        for r in d["rows"]:
            if r.get("shared"):
                flag = "OK" if abs(r["knn"] - 1.0) < 1e-9 else "*** NOT 1.0 ***"
                print(f"  {os.path.basename(f):46s} knn {r['knn']:.6f}  {flag}")

    # ---- the dose ladder, frozen vs trained, on all three measures -----------------
    # the paper's headline correlation is r(input, kNN).  if the frozen checkpoint gives a
    # correlation at least as strong, that correlation is not evidence about learning, and
    # the same question has to be put to CKA and Procrustes before section 5.3 leans on
    # either of them.
    print()
    print("=" * 78)
    print("DOSE LADDER: does the frozen checkpoint already show the correlation?")
    print("=" * 78)
    head = f"{'cell':22s}"
    for _, label in METRICS:
        head += f"{label + ' 0':>14s}{label + ' tr':>14s}"
    print(head)
    ladder = {m: {"frozen": [], "trained": []} for m, _ in METRICS}
    for arm, tag, z, t, _ in got:
        k = input_key(arm)
        doses = sorted(set(z) & set(t))
        line = f"{SHORT[tag]:22s}"
        for m, _ in METRICS:
            r0 = _corr([z[d][k] for d in doses], [z[d][m] for d in doses])
            rt = _corr([t[d][k] for d in doses], [t[d][m] for d in doses])
            ladder[m]["frozen"].append(r0)
            ladder[m]["trained"].append(rt)
            line += f"{r0:>+14.3f}{rt:>+14.3f}"
        print(line)
    print()
    for m, label in METRICS:
        f0 = np.array(ladder[m]["frozen"])
        ft = np.array(ladder[m]["trained"])
        beat = int(np.sum(f0 >= ft))
        print(f"  {label:12s} frozen r mean {np.nanmean(f0):+.3f}, trained r mean "
              f"{np.nanmean(ft):+.3f}; frozen >= trained in {beat}/{len(f0)} cells")
    print("  A frozen correlation at or above the trained one means the dose--response on")
    print("  that measure is forward-pass sensitivity, not learned inheritance.")

    # ---- the decisive quantity ------------------------------------------------------
    print()
    print("=" * 78)
    print("WHAT ADAPTATION DOES  (independent encodings)")
    print("  K0 = frozen, Kind = after 300 steps.  Kind-K0 < 0 means training AMPLIFIES")
    print("  the divergence the encoding creates.")
    print("=" * 78)
    print(f"{'cell':22s}{'dose':>6s}{'K0':>9s}{'Kind':>9s}{'Kind-K0':>10s}"
          f"{'K0/ceil':>9s}{'Kind/ceil':>11s}{'Kind/1.0':>10s}{'Kshr':>9s}")
    deltas = {"text": [], "vision": []}
    retain = {"text": [], "vision": []}
    for arm, tag, z, t, s in got:
        # each condition is read against ITS OWN dose-0 ceiling.  the frozen ceiling is 1.0
        # (same function, same input); the trained ceiling is below 1.0 because adaptation
        # itself costs alignment.  comparing raw values would charge the trained arm for
        # that cost twice.
        #
        # the own-ceiling choice is the generous one for the trained arm, so the raw
        # denominator is printed beside it.  a direction that holds under both is reportable
        # without the reader having to accept the normalisation.
        c0, ct = z[0.0]["knn"], t[0.0]["knn"]
        for dose in sorted(set(z) & set(t)):
            if dose == 0.0:
                continue
            k0, kind = z[dose]["knn"], t[dose]["knn"]
            d = kind - k0
            deltas[arm].append(d)
            retain[arm].append((k0 / c0, kind / ct, kind))
            kshr = s.get(dose, {}).get("knn")
            a = f"{kshr:.4f}" if kshr is not None else "--"
            print(f"{SHORT[tag]:22s}{dose:>6.2f}{k0:>9.4f}{kind:>9.4f}{d:>+10.4f}"
                  f"{k0 / c0:>9.3f}{kind / ct:>11.3f}{kind:>10.3f}{a:>9s}")

    print()
    for arm in ("text", "vision"):
        if deltas[arm]:
            v = np.array(deltas[arm])
            r = np.array(retain[arm])
            print(f"  {arm:6s} Kind-K0 over {len(v)} dosed cells: mean {v.mean():+.4f}  "
                  f"range {v.min():+.4f} to {v.max():+.4f}  "
                  f"negative in {int((v < 0).sum())}/{len(v)}")
            print(f"  {'':6s} fraction of own dose-0 ceiling retained: "
                  f"frozen {r[:, 0].mean():.3f}, trained {r[:, 1].mean():.3f}")
            print(f"  {'':6s} against a raw 1.0 denominator instead: "
                  f"frozen {r[:, 0].mean():.3f}, trained {r[:, 2].mean():.3f}")

    # ---- global structure: the section 5.3 question ---------------------------------
    # 5.3 reports that CKA stays high at full dose while mutual-kNN falls.  That is only a
    # statement about learning if the frozen encoder does not already do it.
    print()
    print("=" * 78)
    print("GLOBAL STRUCTURE AT FULL DOSE  (independent encodings)")
    print("  If CKA_0 is already high, section 5.3's survival of global structure is a")
    print("  property of the forward pass and not of adaptation.")
    print("=" * 78)
    print(f"{'cell':22s}{'CKA_0':>9s}{'CKA_ind':>10s}{'diff':>9s}"
          f"{'Pro_0':>9s}{'Pro_ind':>10s}{'diff':>9s}{'kNN_0':>9s}{'kNN_ind':>10s}")
    glob_rows = []
    for arm, tag, z, t, s in got:
        if 1.0 not in z or 1.0 not in t:
            continue
        c0, ci = z[1.0]["cka"], t[1.0]["cka"]
        p0, pi = z[1.0]["procr"], t[1.0]["procr"]
        glob_rows.append((arm, tag, z, t, s))
        print(f"{SHORT[tag]:22s}{c0:>9.4f}{ci:>10.4f}{ci - c0:>+9.4f}"
              f"{p0:>9.4f}{pi:>10.4f}{pi - p0:>+9.4f}"
              f"{z[1.0]['knn']:>9.4f}{t[1.0]['knn']:>10.4f}")
    if glob_rows:
        c0s = np.array([z[1.0]["cka"] for _, _, z, _, _ in glob_rows])
        print()
        print(f"  frozen full-dose CKA: min {c0s.min():.4f}, max {c0s.max():.4f}, "
              f"mean {c0s.mean():.4f}")
        print("  Read against the trained full-dose CKA in Tables 1 and 2 "
              "(0.933--0.958 text, 0.761--0.878 vision).")

    # ---- the paper tables ---------------------------------------------------------------
    # TWO floats, one per results subsection: local alignment in 4.4, global structure in
    # 4.5.  They were briefly merged when both landed six pages past their prose; the fix is
    # a \FloatBarrier at each subsection end, not one oversized table serving two arguments.
    full = [(arm, tag, z, t, s) for arm, tag, z, t, s in got if 1.0 in z and 1.0 in t]

    lines = [
        "% GENERATED BY step0_table.py -- do not edit by hand.",
        "% Regenerate:  ./venv/bin/python step0_table.py",
        "",
        r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{4pt}",
        r"\caption{\textbf{Frozen versus adapted, at full dose.} Mutual-$k$NN with "
        r"independently drawn encodings for the frozen pretrained checkpoint ($K_0$, no "
        r"training) and after 300 steps ($K_\text{ind}$). A gap is present at step zero "
        r"because a fixed function given different inputs returns different outputs, so the "
        r"quantity bearing on learning is the change and not the gap. $K_\text{shr}$ is the "
        r"trained shared-encoding cell; its step-zero counterpart is $1.0$ by construction "
        r"and was measured at exactly $1.000000$ on all eight checkpoints, which is also the "
        r"determinism check on the embedding path. Adaptation raises alignment in every "
        r"row.}\label{tab:step0}",
        r"\begin{tabular}{lcccc}\toprule",
        r"cell & $K_0$ & $K_\text{ind}$ & $K_\text{ind}-K_0$ & $K_\text{shr}$\\\midrule",
    ]
    for arm, tag, z, t, s in full:
        kshr = s.get(1.0, {}).get("knn")
        a = f"{kshr:.4f}" if kshr is not None else "--"
        lines.append(f"{SHORT[tag]} & {z[1.0]['knn']:.4f} & {t[1.0]['knn']:.4f} & "
                     f"${t[1.0]['knn'] - z[1.0]['knn']:+.4f}$ & {a}\\\\")
    lines += [r"\bottomrule\end{tabular}\end{table}", ""]
    out = os.path.join(PAPER, "tab_step0.tex")
    with open(out, "w") as f:
        f.write("\n".join(lines))
    print(f"\nwrote {out}")

    # the global-structure companion.  same rows, the other two measures, its own float.
    glines = [
        "% GENERATED BY step0_table.py -- do not edit by hand.",
        "% Regenerate:  ./venv/bin/python step0_table.py",
        "",
        r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{4pt}",
        r"\caption{\textbf{Global structure splits by modality.} CKA and Procrustes $R^2$ at "
        r"full dose with independently drawn encodings, frozen (subscript $0$) and after 300 "
        r"steps (subscript $\text{ind}$). Global similarity survives a recoding that local "
        r"neighbourhood identity does not; this table asks how much of that survival requires "
        r"adaptation. A high frozen value means a fixed encoder already returns a "
        r"similarly-shaped cloud for a recoded input, so the survival is a property of the "
        r"forward pass. Text CKA is of that kind; vision CKA and both Procrustes columns are "
        r"not.}\label{tab:step0global}",
        r"\begin{tabular}{lcc c cc}\toprule",
        r" & \multicolumn{2}{c}{CKA} & & \multicolumn{2}{c}{Procrustes $R^2$}\\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){5-6}",
        r"cell & $0$ & $\text{ind}$ & & $0$ & $\text{ind}$\\\midrule",
    ]
    for arm, tag, z, t, s in full:
        glines.append(
            f"{SHORT[tag]} & {z[1.0]['cka']:.4f} & {t[1.0]['cka']:.4f} & & "
            f"{z[1.0]['procr']:.4f} & {t[1.0]['procr']:.4f}\\\\")
    glines += [r"\bottomrule\end{tabular}\end{table}", ""]
    gout = os.path.join(PAPER, "tab_step0_global.tex")
    with open(gout, "w") as f:
        f.write("\n".join(glines))
    print(f"wrote {gout}")


if __name__ == "__main__":
    main()

"""WHAT THE BIJECTION DOES TO INPUT GEOMETRY -- and what it does not.

The paper plots alignment against a quantity it calls input similarity.  In vision that is
the mean per-image Pearson correlation between the two arms' versions of the same
photograph; in text it is the mean per-passage bag-of-words cosine between the two arms'
versions of the same passage.  Both fall to roughly zero at full dose, and the paper reads
the fall as the input's geometry being taken apart.

It is not.  Those measures are per-item CORRESPONDENCE: they ask how much arm A's copy of
photograph i looks like arm B's copy of photograph i.  Geometry is a different question --
how the items sit relative to ONE ANOTHER within an arm -- and this script measures it.

The measurement is not expected to be close.  It is expected to be exact, for a reason
worth stating before the numbers arrive.

    The vision transform displaces patches, permutes channels and negates channels.  Write
    it on the flattened image as T(x) = s (*) Px + c, where P permutes coordinates, s is
    +-1 per coordinate (negation) and c is the constant 255 on negated coordinates.  The
    same T is applied to every image in the set.  The text cipher is a single-cycle
    derangement over word types, which on bag-of-words vectors is a coordinate permutation:
    the same form with s = 1 and c = 0.

    metrics.knn_sets column-centres before taking cosines.  The column mean of the
    transformed set is s (*) P(mu) + c, so a centred transformed row is s (*) P(x - mu) =
    Q(x - mu) with Q = diag(s)P orthogonal.  Cosines between centred rows are therefore
    unchanged, and so is every nearest-neighbour set.

    So the arms' inputs have IDENTICAL geometry, at every dose, under the same metric the
    paper uses to score the models.  Not similar: identical, by construction.

That matters for what the paper can claim.  Two models are handed inputs whose relational
geometry is the same object and whose per-item correspondence has been destroyed, and their
representations diverge anyway.  The divergence therefore cannot be inherited from a
difference in input geometry, because there is no such difference.  What differs between
the arms is the coordinate system -- which position carries which content -- and what the
model is bound to is the fixed map from coordinates to features that its architecture and
pretraining installed.

Read against the step-zero baseline this is the whole story in three numbers, at full dose
on DINOv2-S: the inputs agree at 1.0000, the frozen encoder's representations of them agree
at 0.1675, and after 300 steps of adaptation they agree at 0.4448.  The gap between the
first and second is the encoder's position-boundness.  The closing between the second and
the third is what adaptation buys.

Nothing here needs a GPU or a trained model.  It is numpy over the evaluation set.

Usage:
    python input_geometry.py --arm vision
    python input_geometry.py --arm text
    python input_geometry.py --arm both --n-eval 2000
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter

import numpy as np

import metrics as M

DOSES = [0.0, 0.25, 0.5, 0.75, 1.0]
HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, "paper")


def knn_sets_f32(F: np.ndarray, k: int) -> np.ndarray:
    """metrics.knn_sets in float32.

    Identical arithmetic, held in single precision because a flattened 224x224x3 image set
    is large enough that the float64 copy matters on a laptop.  The invariance under test
    is exact in exact arithmetic, so any departure here is float32 noise on ties and is
    reported rather than hidden.
    """
    F = np.asarray(F, dtype=np.float32)
    F -= F.mean(0, keepdims=True)
    F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-8)
    S = F @ F.T
    np.fill_diagonal(S, -np.inf)
    return np.argpartition(-S, kth=k - 1, axis=1)[:, :k]


def overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    return float(np.mean([len(set(x) & set(y)) for x, y in zip(a, b)]) / k)


# ---------------------------------------------------------------------------
# vision
# ---------------------------------------------------------------------------

def run_vision(args) -> list[dict]:
    import vision_swap as V
    Xev, _ = V.load_imagenette("val", args.n_eval)
    npatch = (224 // args.patch) ** 2
    print(f"{len(Xev)} eval photographs, {npatch} patch positions", flush=True)

    flat = lambda A: A.reshape(len(A), -1)
    g_orig = knn_sets_f32(flat(Xev), args.k)

    out = []
    for dose in DOSES:
        ta = V.make_transform(npatch, dose, seed=1000)     # rep 0, exactly as the sweep
        tb = V.make_transform(npatch, dose, seed=2000)
        A = V.apply_transform(Xev, ta, args.patch)
        B = V.apply_transform(Xev, tb, args.patch)
        ga = knn_sets_f32(flat(A), args.k)
        gb = knn_sets_f32(flat(B), args.k)
        row = {"arm": "vision", "dose": dose,
               "geom_a_vs_b": overlap(ga, gb, args.k),
               "geom_a_vs_orig": overlap(ga, g_orig, args.k),
               "geom_b_vs_orig": overlap(gb, g_orig, args.k)}
        row.update(V.input_sims(A, B, args.patch))         # the paper's correspondence axis
        out.append(row)
        print(f"  dose {dose:.2f}  input geometry A~B {row['geom_a_vs_b']:.4f}   "
              f"A~orig {row['geom_a_vs_orig']:.4f}   "
              f"per-image pixel corr {row['pixel_corr']:.4f}", flush=True)
        del A, B
    return out


# ---------------------------------------------------------------------------
# text
# ---------------------------------------------------------------------------

def _bow(passages: list[str], types: list[str]) -> np.ndarray:
    """Count matrix over a FIXED type list, shared by every arm and dose.

    The type list must be fixed across arms, otherwise a permutation of the columns would
    be silently undone by rebuilding the vocabulary from each arm's own text, and the
    measurement would be vacuous.
    """
    import text_swap as T
    idx = {w: i for i, w in enumerate(types)}
    Xb = np.zeros((len(passages), len(types)), dtype=np.float32)
    for r, p in enumerate(passages):
        for w, n in Counter(T.WORD.findall(p)).items():
            j = idx.get(w)
            if j is not None:
                Xb[r, j] = n
    return Xb


def run_text(args) -> list[dict]:
    import text_swap as T
    tr, ev = T.load_wikitext(args.n_train, args.n_eval)
    vocab = T.build_vocab(tr, args.vocab)
    print(f"{len(ev)} eval passages; cipher vocabulary {len(vocab)} word types", flush=True)

    # every word type appearing anywhere in the evaluation set, under any arm, at any dose.
    # a cipher can only map a vocabulary type onto another vocabulary type, so the union of
    # the untransformed evaluation vocabulary with the cipher vocabulary is closed under
    # every transform used here.
    types = sorted(set().union(*(set(T.WORD.findall(p)) for p in ev)) | set(vocab))
    print(f"{len(types)} fixed bag-of-words columns", flush=True)

    g_orig = knn_sets_f32(_bow(ev, types), args.k)

    out = []
    for dose in DOSES:
        ca = T.cipher(vocab, dose, seed=1000)
        cb = T.cipher(vocab, dose, seed=2000)
        evA, evB = T.encipher(ev, ca), T.encipher(ev, cb)
        ga = knn_sets_f32(_bow(evA, types), args.k)
        gb = knn_sets_f32(_bow(evB, types), args.k)
        row = {"arm": "text", "dose": dose,
               "geom_a_vs_b": overlap(ga, gb, args.k),
               "geom_a_vs_orig": overlap(ga, g_orig, args.k),
               "geom_b_vs_orig": overlap(gb, g_orig, args.k),
               "input_sim": T.word_similarity(evA, evB)}
        out.append(row)
        print(f"  dose {dose:.2f}  input geometry A~B {row['geom_a_vs_b']:.4f}   "
              f"A~orig {row['geom_a_vs_orig']:.4f}   "
              f"per-passage BoW cosine {row['input_sim']:.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------

def emit_table(rows: list[dict]) -> None:
    lines = [
        "% GENERATED BY input_geometry.py -- do not edit by hand.",
        "% Regenerate:  ./venv/bin/python input_geometry.py --arm both",
        "",
        r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{4pt}",
        r"\caption{\textbf{The recoding removes correspondence, not geometry.} For each "
        r"dose, `correspondence' is the per-item similarity between the two arms' versions "
        r"of the same item---the axis against which alignment is reported in Tables "
        r"\ref{tab:textswap} and \ref{tab:visionswap}. `geometry' is mutual-$k$NN between "
        r"the two arms' evaluation sets in input space, computed with the same metric used "
        r"on representations. The transforms are coordinate permutations with sign flips, "
        r"so after column centring they act as orthogonal maps and leave every "
        r"neighbourhood set intact. The arms are therefore handed inputs of identical "
        r"relational geometry, and their representations diverge regardless.}"
        r"\label{tab:inputgeom}",
        r"\begin{tabular}{llcc}\toprule",
        r"arm & dose & correspondence & geometry $A$ vs $B$\\\midrule",
    ]
    for r in rows:
        corr = r.get("input_sim", r.get("pixel_corr"))
        lines.append(f"{r['arm']} & ${r['dose']:.2f}$ & ${corr:.4f}$ & "
                     f"${r['geom_a_vs_b']:.4f}$\\\\")
    lines += [r"\bottomrule\end{tabular}\end{table}", ""]
    out = os.path.join(PAPER, "tab_inputgeom.tex")
    os.makedirs(PAPER, exist_ok=True)
    with open(out, "w") as f:
        f.write("\n".join(lines))
    print(f"\nwrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["text", "vision", "both"], default="both")
    ap.add_argument("--n-train", type=int, default=8000)
    ap.add_argument("--n-eval", type=int, default=0)
    ap.add_argument("--vocab", type=int, default=5000)
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()

    rows = []
    if args.arm in ("text", "both"):
        a = argparse.Namespace(**vars(args))
        a.n_eval = args.n_eval or 1024
        print("########## TEXT ##########", flush=True)
        rows += run_text(a)
    if args.arm in ("vision", "both"):
        a = argparse.Namespace(**vars(args))
        a.n_eval = args.n_eval or 2000
        print("\n########## VISION ##########", flush=True)
        rows += run_vision(a)

    with open(os.path.join(HERE, "results_input_geometry.json"), "w") as f:
        json.dump({"k": args.k, "rows": rows}, f, indent=2)
    print("\nwrote results_input_geometry.json")

    off = [r for r in rows if abs(r["geom_a_vs_b"] - 1.0) > 1e-9]
    if off:
        print("\nNOT exactly 1.0 in these cells (float32 tie-breaking, or a transform that "
              "is not an isometry -- check before reporting):")
        for r in off:
            print(f"  {r['arm']:7s} dose {r['dose']:.2f}  {r['geom_a_vs_b']:.6f}")
    else:
        print("\nInput geometry is identical between arms at every dose, as predicted.")
    emit_table(rows)


if __name__ == "__main__":
    main()

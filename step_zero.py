"""THE STEP-ZERO BASELINE.

Every cell in the main sweep and in the competence control is measured after 300 steps of
adaptation.  That leaves one thing unmeasured, and it is the thing a referee will ask for
first: how much of the shared-versus-independent gap exists BEFORE any training?

    Both arms start from the same pretrained checkpoint.  In the SHARED condition they are
    then handed byte-identical inputs.  At step zero that makes them the same function
    evaluated at the same point, so their representations are identical and mutual-kNN is
    1.0 by construction -- not by learning.  In the INDEPENDENT condition the same frozen
    checkpoint is handed two differently-ciphered corpora, and it will already produce
    different neighbourhoods, because a different input to a fixed function gives a
    different output.

So a gap exists at step zero whatever training does.  The quantity the paper's claim
actually rests on is therefore not the gap but the CHANGE in the gap:

    K0     independent arms, frozen checkpoint     (measured here)
    Kind   independent arms, after 300 steps       (the main sweep)
    Kshr   shared arms, after 300 steps            (the competence control)

    Kind - K0   what adaptation does to two models handed different geometry.
                Negative means training AMPLIFIES the divergence the encoding creates --
                the models are not merely reacting to their inputs, they are specialising
                to them.  Positive means adaptation partially pulls them back together.

    1 - Kshr    what adaptation costs two models handed IDENTICAL geometry.  This is the
                instability floor measured a second way, and it should agree with the
                dose-0 instability numbers.

This script trains nothing.  It loads each pretrained checkpoint once, embeds the
evaluation set under both arms' transforms, and reports the metrics.  Data loading,
transforms and metrics are imported from the experiment scripts rather than reimplemented,
so the numbers are comparable to the trained cells cell-for-cell.

A note on the text arm: at step zero LoRA contributes nothing (its B matrix is zero-
initialised) and full fine-tuning has not yet moved a weight, so the two modes share one
baseline per checkpoint.  We report three text models, not four configurations.

Usage:
    python step_zero.py --arm text
    python step_zero.py --arm vision
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

import metrics as M
import text_swap as T
import vision_swap as V

DOSES = [0.0, 0.25, 0.5, 0.75, 1.0]


def _metrics(XA: np.ndarray, XB: np.ndarray, k: int) -> dict:
    return {"knn": M.mutual_knn(XA, XB, k),
            "procr": M.procrustes_r2(XA, XB),
            "cka": M.cka(XA, XB),
            "shuffled": M.shuffled_null(XA, XB, k=k, reps=3)[0]}


# ---------------------------------------------------------------------------
# text
# ---------------------------------------------------------------------------

def load_frozen_text(repo: str):
    """The pretrained checkpoint, untouched.  Same dtype and device as the trained arm."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(repo)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    m = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=dt).to(dev)
    m.eval()
    return m, tok


def run_text(args) -> None:
    tr, ev = T.load_wikitext(args.n_train, args.n_eval)
    vocab = T.build_vocab(tr, args.vocab)
    print(f"corpus {len(tr)} train / {len(ev)} eval passages; cipher vocabulary "
          f"{len(vocab)} word types", flush=True)

    for repo in args.models.split(","):
        repo = repo.strip()
        if not repo:
            continue
        tag = repo.split("/")[-1]
        out_path = f"results_step0_text_{tag}.json"
        print(f"\n########## STEP ZERO text {tag} ##########", flush=True)
        m, tok = load_frozen_text(repo)
        res = {"arm": "text", "model": repo, "trained": False,
               "config": vars(args), "rows": []}

        for dose in DOSES:
            ca = T.cipher(vocab, dose, seed=1000)          # rep 0, exactly as the sweep
            cb = T.cipher(vocab, dose, seed=2000)
            evA, evB = T.encipher(ev, ca), T.encipher(ev, cb)
            XA = T.embed(m, tok, evA)
            XB = T.embed(m, tok, evB)
            row = {"dose": dose, "shared": False,
                   "input_sim": T.word_similarity(evA, evB),
                   "loss_a": T.lm_loss(m, tok, evA),
                   "loss_b": T.lm_loss(m, tok, evB)}
            row.update(_metrics(XA, XB, args.k))
            res["rows"].append(row)
            print(f"  independent dose {dose:.2f}  input {row['input_sim']:.4f}  "
                  f"knn {row['knn']:.4f}  cka {row['cka']:.4f}  "
                  f"loss {row['loss_a']:.3f}/{row['loss_b']:.3f}", flush=True)

            # The shared condition at step zero is the same frozen function evaluated at
            # the same point.  We measure it rather than assert it, at full dose, as a
            # determinism check on the embedding path: it must come out at exactly 1.0.
            if dose == 1.0:
                XS = T.embed(m, tok, evA)
                srow = {"dose": dose, "shared": True, "input_sim": 1.0,
                        "loss_a": row["loss_a"], "loss_b": row["loss_a"]}
                srow.update(_metrics(XA, XS, args.k))
                res["rows"].append(srow)
                print(f"  shared      dose {dose:.2f}  knn {srow['knn']:.4f} "
                      f"(1.0 expected by construction)", flush=True)

            with open(out_path, "w") as f:
                json.dump(res, f, indent=2)

        del m
        torch.cuda.empty_cache()
        print(f"wrote {out_path}", flush=True)


# ---------------------------------------------------------------------------
# vision
# ---------------------------------------------------------------------------

def run_vision(args) -> None:
    Xev, yev = V.load_imagenette("val", args.n_eval)
    npatch = (224 // args.patch) ** 2
    print(f"{len(Xev)} eval real ImageNet photographs, {npatch} patches", flush=True)

    for repo in args.models.split(","):
        repo = repo.strip()
        if not repo:
            continue
        tag = repo.split("/")[-1]
        out_path = f"results_step0_vision_{tag}.json"
        print(f"\n########## STEP ZERO vision {tag} ##########", flush=True)
        m, clip = V._load(repo)
        m = m.to(V.DEV)
        m.eval()
        res = {"arm": "vision", "model": repo, "trained": False,
               "config": vars(args), "rows": []}

        for dose in DOSES:
            ta = V.make_transform(npatch, dose, seed=1000)  # rep 0, exactly as the sweep
            tb = V.make_transform(npatch, dose, seed=2000)
            evA = V.apply_transform(Xev, ta, args.patch)
            evB = V.apply_transform(Xev, tb, args.patch)
            XA = V.embed(m, evA, clip)
            XB = V.embed(m, evB, clip)
            row = {"dose": dose, "shared": False}
            row.update(V.input_sims(evA, evB, args.patch))
            row.update({"probe_a": V.probe_acc(XA, yev), "probe_b": V.probe_acc(XB, yev)})
            row.update(_metrics(XA, XB, args.k))
            res["rows"].append(row)
            print(f"  independent dose {dose:.2f}  input {row['pixel_corr']:.4f}  "
                  f"knn {row['knn']:.4f}  cka {row['cka']:.4f}  "
                  f"probe {row['probe_a']:.3f}/{row['probe_b']:.3f}", flush=True)

            if dose == 1.0:
                XS = V.embed(m, evA, clip)
                srow = {"dose": dose, "shared": True, "pixel_corr": 1.0,
                        "colour_hist": 1.0, "patch_multiset": 1.0,
                        "probe_a": row["probe_a"], "probe_b": row["probe_a"]}
                srow.update(_metrics(XA, XS, args.k))
                res["rows"].append(srow)
                print(f"  shared      dose {dose:.2f}  knn {srow['knn']:.4f} "
                      f"(1.0 expected by construction)", flush=True)

            with open(out_path, "w") as f:
                json.dump(res, f, indent=2)

        del m
        torch.cuda.empty_cache() if V.DEV.type == "cuda" else None
        print(f"wrote {out_path}", flush=True)


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["text", "vision"], required=True)
    ap.add_argument("--models", type=str, default="")
    ap.add_argument("--n-train", type=int, default=8000)
    ap.add_argument("--n-eval", type=int, default=0)
    ap.add_argument("--vocab", type=int, default=5000)
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()

    # the sweep's defaults, per arm, so the baseline is measured on the same evaluation set
    if args.arm == "text":
        args.n_eval = args.n_eval or 1024
        args.models = args.models or ("Qwen/Qwen2.5-0.5B,Qwen/Qwen2.5-1.5B,"
                                      "Qwen/Qwen2.5-7B")
        run_text(args)
    else:
        args.n_eval = args.n_eval or 2000
        args.models = args.models or ("facebook/dinov2-small,facebook/dinov2-base,"
                                      "facebook/dinov2-large,openai/clip-vit-base-patch32,"
                                      "openai/clip-vit-large-patch14")
        run_vision(args)


if __name__ == "__main__":
    main()

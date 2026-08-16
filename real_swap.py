"""The swap test on real photographs, with real human labels.

Everything in this file runs on CIFAR-100: 60,000 real photographs carrying two
independently-authored human label sets (100 fine classes, 20 coarse superclasses).
Nothing is manufactured.  The manipulations are applied *to* real data, and each one is
a bijection, so no information is added or destroyed at any dose.

Two axes are manipulated independently.

SURFACE AXIS -- how the world looks, holding what it is fixed.
    The image is cut into blocks and a fraction `d` of them are displaced by a fixed
    permutation.  The permutation is invertible, so the photograph's content is
    recoverable in full; only the pixel geometry moves.  Labels are untouched, so the
    classification problem is identical at every dose.

    The competence confound is handled by construction.  Comparing a clean encoder
    against a scrambled one would confound "geometry moved" with "the scrambled model
    simply learned less".  So at every dose BOTH encoders get their own independently
    drawn permutation of the SAME severity.  The two learning problems are then
    statistically identical -- same block size, same number of blocks displaced, same
    difficulty -- and differ only in WHICH permutation.  Accuracy is matched by
    symmetry rather than by hope, and is measured at every cell to confirm it.

    At d = 0 both permutations are the identity, which is the control: two encoders
    trained on the same real photographs, giving the alignment ceiling for this setup.

WORLD-STORY AXIS -- what the world is said to be, holding how it looks fixed.
    Identical pixels; only the supervision's account of the world's structure changes.

        fine        the 100 real classes
        coarse      the 20 real superclasses, a coarser but equally human account
        scrambled   20 groups of 5 fine classes assigned arbitrarily.  Same task shape
                    and same learnability as `coarse` (the mapping is deterministic per
                    fine class, so nothing must be memorised per image), but the
                    grouping carries no semantics.  This is the condition that asks
                    whether the world-story has to be TRUE for geometry to form.
        renamed     the 100 fine classes with their names permuted -- dog is called cat.

    `renamed` is included as a control, not as evidence.  Permuting names leaves the
    partition of images into classes identical, so both hypotheses under test predict
    that nothing moves; it discriminates nothing on its own.  It earns its place by
    checking the instrument: if our alignment metric moved here, it would be responding
    to something other than representation geometry, and every other number would be
    suspect.

THE COMPARISON THE PAPER TURNS ON
    Both axes are measured with the same metrics on the same encoder family, so they
    can be put side by side:

        does representation geometry move more when the world's STRUCTURE is restated,
        or when the same world's SURFACE is scrambled?

    A Platonic account predicts the first.  The account under test predicts the second.
    They are not close, and this file measures the gap.

Usage:
    python real_swap.py --arm surface --seeds 3
    python real_swap.py --arm world   --seeds 3
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import metrics as M

DEV = torch.device("cuda" if torch.cuda.is_available() else
                   ("mps" if torch.backends.mps.is_available() else "cpu"))

# CIFAR-100's own coarse mapping: fine class index -> superclass index.  This is the
# dataset's published human grouping, not one we invented.
COARSE_MAP = np.array([
    4, 1, 14, 8, 0, 6, 7, 7, 18, 3, 3, 14, 9, 18, 7, 11, 3, 9, 7, 11,
    6, 11, 5, 10, 7, 6, 13, 15, 3, 15, 0, 11, 1, 10, 12, 14, 16, 9, 11, 5,
    5, 19, 8, 8, 15, 13, 14, 17, 18, 10, 16, 4, 17, 4, 2, 0, 17, 4, 18, 17,
    10, 3, 2, 12, 12, 16, 12, 1, 9, 19, 2, 10, 0, 1, 16, 12, 9, 13, 15, 13,
    16, 19, 2, 4, 6, 19, 5, 5, 8, 19, 18, 1, 2, 15, 6, 0, 17, 8, 14, 13])


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def load_cifar100(root: str = "data", limit: int = 0) -> tuple:
    """Real photographs and both real label sets.  Returned as uint8 arrays so the
    surface transform operates on the raw pixels, before any normalisation.

    `limit` subsamples for smoke tests only; the reported runs use the full set.
    """
    from torchvision.datasets import CIFAR100
    tr = CIFAR100(root=root, train=True, download=True)
    te = CIFAR100(root=root, train=False, download=True)
    Xtr = np.asarray(tr.data)                      # (50000, 32, 32, 3) uint8
    Xte = np.asarray(te.data)
    ytr = np.asarray(tr.targets)
    yte = np.asarray(te.targets)
    if limit:
        Xtr, ytr = Xtr[:limit], ytr[:limit]
        Xte, yte = Xte[:limit // 4], yte[:limit // 4]
    return Xtr, ytr, Xte, yte


# ---------------------------------------------------------------------------
# the surface transform
# ---------------------------------------------------------------------------

def block_perm(n_blocks: int, dose: float, seed: int) -> np.ndarray:
    """A permutation of block indices that displaces `dose` of them and fixes the rest.

    Invertible by construction (it is a permutation), so the transform destroys no
    information at any dose.  `dose` controls only how far the pixel geometry moves.
    """
    p = np.arange(n_blocks)
    k = int(round(dose * n_blocks))
    if k < 2:
        return p
    rng = np.random.default_rng(seed)
    idx = rng.choice(n_blocks, size=k, replace=False)
    # roll rather than shuffle so that every selected block is guaranteed to move --
    # a plain shuffle leaves fixed points and would understate the dose it claims
    p[idx] = idx[np.roll(np.arange(k), 1)]
    return p


def apply_blocks(X: np.ndarray, perm: np.ndarray, bs: int) -> np.ndarray:
    """Apply a block permutation to a batch of HWC images."""
    if np.array_equal(perm, np.arange(len(perm))):
        return X
    n, h, w, c = X.shape
    gh, gw = h // bs, w // bs
    t = X.reshape(n, gh, bs, gw, bs, c).transpose(0, 1, 3, 2, 4, 5)   # n,gh,gw,bs,bs,c
    t = t.reshape(n, gh * gw, bs, bs, c)[:, perm]
    t = t.reshape(n, gh, gw, bs, bs, c).transpose(0, 1, 3, 2, 4, 5)
    return t.reshape(n, h, w, c)


def pixel_corr(A: np.ndarray, B: np.ndarray) -> float:
    """Input-side similarity, the same quantity used in the toy dose-response: mean
    per-image correlation between the two surfaces of the same photograph."""
    a = A.reshape(len(A), -1).astype(np.float64)
    b = B.reshape(len(B), -1).astype(np.float64)
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    n = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9
    return float(np.mean((a * b).sum(1) / n))


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def resnet18(n_classes: int) -> nn.Module:
    """torchvision ResNet-18 with the standard CIFAR stem (3x3, no max-pool)."""
    from torchvision.models import resnet18 as _r18
    m = _r18(weights=None, num_classes=n_classes)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m


MEAN = torch.tensor([0.5071, 0.4865, 0.4409]).view(1, 3, 1, 1)
STD = torch.tensor([0.2673, 0.2564, 0.2762]).view(1, 3, 1, 1)


def _to_tensor(X: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(X)).permute(0, 3, 1, 2).float() / 255.0
    return (t - MEAN) / STD


def train(X: np.ndarray, y: np.ndarray, n_classes: int, epochs: int, seed: int,
          bs: int = 256, lr: float = 0.1, augment: bool = True) -> nn.Module:
    """Supervised training on real photographs and real labels.

    Augmentation is flip + shift.  Both are applied in the transformed space, i.e. after
    the block permutation, so the two arms of a dose level are augmented identically and
    the augmentation cannot itself favour the unscrambled surface.
    """
    torch.manual_seed(seed)
    m = resnet18(n_classes).to(DEV)
    Xt = _to_tensor(X)
    yt = torch.from_numpy(y).long()
    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4,
                          nesterov=True)
    steps = epochs * (len(Xt) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    scaler = torch.amp.GradScaler(enabled=DEV.type == "cuda")
    g = torch.Generator().manual_seed(seed)
    m.train()
    step = 0
    for ep in range(epochs):
        order = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt) - bs + 1, bs):
            idx = order[i:i + bs]
            xb = Xt[idx].to(DEV, non_blocking=True)
            yb = yt[idx].to(DEV, non_blocking=True)
            if augment:
                if torch.rand(1, generator=g).item() < 0.5:
                    xb = torch.flip(xb, dims=[3])
                sx, sy = (torch.randint(-4, 5, (2,), generator=g)).tolist()
                xb = torch.roll(xb, shifts=(sx, sy), dims=(2, 3))
                # flip/roll leave a non-contiguous view, which some backends refuse to
                # differentiate through
                xb = xb.contiguous()
            with torch.amp.autocast(DEV.type, enabled=DEV.type == "cuda"):
                loss = F.cross_entropy(m(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"      ep {ep:3d}  loss {loss.item():.3f}", flush=True)
    m.eval()
    return m


@torch.no_grad()
def embed(m: nn.Module, X: np.ndarray, bs: int = 512) -> np.ndarray:
    """Penultimate (512-d) features -- the representation whose geometry we compare."""
    body = nn.Sequential(*(list(m.children())[:-1]))
    Xt = _to_tensor(X)
    out = []
    for i in range(0, len(Xt), bs):
        h = body(Xt[i:i + bs].to(DEV))
        out.append(h.flatten(1).float().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


@torch.no_grad()
def accuracy(m: nn.Module, X: np.ndarray, y: np.ndarray, bs: int = 512) -> float:
    """The competence control: did this encoder actually learn the world?"""
    Xt = _to_tensor(X)
    correct = 0
    for i in range(0, len(Xt), bs):
        p = m(Xt[i:i + bs].to(DEV)).argmax(1).cpu().numpy()
        correct += int((p == y[i:i + bs]).sum())
    return correct / len(y)


def compare(Xa: np.ndarray, Xb: np.ndarray, k: int) -> dict:
    return {
        "knn": M.mutual_knn(Xa, Xb, k),
        "procr": M.procrustes_r2(Xa, Xb),
        "cka": M.cka(Xa, Xb),
        "shuffled_null": M.shuffled_null(Xa, Xb, k=k, reps=3)[0],
    }


# ---------------------------------------------------------------------------
# arm 1: surface
# ---------------------------------------------------------------------------

DOSES = [0.0, 0.25, 0.5, 0.75, 1.0]


def run_surface(args) -> dict:
    Xtr, ytr, Xte, yte = load_cifar100(limit=args.limit)
    gh = 32 // args.block
    n_blocks = gh * gh
    runs = []
    for s in _seeds(args):
        rows = []
        for dose in DOSES:
            # two INDEPENDENT permutations of the same severity: the tasks are
            # statistically identical, so competence is matched and only the surface
            # differs between the two encoders
            pa = block_perm(n_blocks, dose, seed=1000 + 17 * s)
            pb = block_perm(n_blocks, dose, seed=2000 + 17 * s)
            trA, teA = apply_blocks(Xtr, pa, args.block), apply_blocks(Xte, pa, args.block)
            trB, teB = apply_blocks(Xtr, pb, args.block), apply_blocks(Xte, pb, args.block)

            print(f"  [surface] seed {s} dose {dose:.2f}  encoder A", flush=True)
            mA = train(trA, ytr, 100, args.epochs, seed=10 + s, augment=not args.no_aug)
            print(f"  [surface] seed {s} dose {dose:.2f}  encoder B", flush=True)
            mB = train(trB, ytr, 100, args.epochs, seed=50 + s, augment=not args.no_aug)

            row = {"dose": dose,
                   "input_corr": pixel_corr(teA, teB),
                   "acc_a": accuracy(mA, teA, yte),
                   "acc_b": accuracy(mB, teB, yte)}
            # each encoder is shown ITS OWN surface of the SAME photograph, so index i
            # is the same real image on both sides
            row.update(compare(embed(mA, teA), embed(mB, teB), args.k))
            del mA, mB
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
            rows.append(row)
            print(f"    -> input {row['input_corr']:.4f}  knn {row['knn']:.4f}  "
                  f"procr {row['procr']:>6.3f}  acc {row['acc_a']:.3f}/{row['acc_b']:.3f}",
                  flush=True)
            _save(args.out, {"config": vars(args), "arm": "surface",
                             "runs": runs + [rows]})
        runs.append(rows)
    return {"config": vars(args), "arm": "surface", "seed_ids": _seeds(args),
            "runs": runs}


# ---------------------------------------------------------------------------
# arm 2: world-story
# ---------------------------------------------------------------------------

def label_sets(ytr: np.ndarray, yte: np.ndarray, seed: int) -> dict:
    """Four accounts of the same photographs.  All are deterministic functions of the
    fine class, so all are equally learnable -- none requires per-image memorisation."""
    rng = np.random.default_rng(seed)
    # arbitrary 20-way grouping at the same granularity as the real superclasses
    scram_map = np.repeat(np.arange(20), 5)[rng.permutation(100)]
    rename = rng.permutation(100)
    return {
        "fine":      (ytr, yte, 100),
        "coarse":    (COARSE_MAP[ytr], COARSE_MAP[yte], 20),
        "scrambled": (scram_map[ytr], scram_map[yte], 20),
        "renamed":   (rename[ytr], rename[yte], 100),
    }


def run_world(args) -> dict:
    Xtr, ytr, Xte, yte = load_cifar100(limit=args.limit)
    runs = []
    for s in _seeds(args):
        sets = label_sets(ytr, yte, seed=7 + s)
        emb, acc = {}, {}
        # `fine2` is the same world-story trained twice under a different seed: the
        # ceiling for this arm, i.e. how much alignment two encoders lose to seed noise
        # alone.  Every cross-story number below is read against it.
        #
        # Seeds are assigned so that EVERY reported pair differs in initialisation.  If
        # the cross-story models shared a seed with `fine` while the ceiling pair did
        # not, cross-story alignment would be inflated by shared initialisation alone
        # and would beat its own ceiling for a reason that has nothing to do with the
        # hypothesis.
        jobs = [("fine", 10 + s), ("fine2", 90 + s), ("coarse", 90 + s),
                ("scrambled", 170 + s), ("renamed", 90 + s)]
        for name, sd in jobs:
            key = "fine" if name == "fine2" else name
            ytr_c, yte_c, nc = sets[key]
            print(f"  [world] seed {s} {name}", flush=True)
            m = train(Xtr, ytr_c, nc, args.epochs, seed=sd, augment=not args.no_aug)
            emb[name] = embed(m, Xte)
            acc[name] = accuracy(m, Xte, yte_c)
            del m
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
            print(f"    {name} acc {acc[name]:.3f}", flush=True)

        pairs = [("fine", "fine2"), ("fine", "coarse"), ("fine", "scrambled"),
                 ("fine", "renamed"), ("coarse", "scrambled")]
        rows = []
        for a, b in pairs:
            r = {"pair": f"{a}|{b}", "acc_a": acc[a], "acc_b": acc[b]}
            r.update(compare(emb[a], emb[b], args.k))
            rows.append(r)
            print(f"    -> {a:<10}vs {b:<10} knn {r['knn']:.4f}  "
                  f"procr {r['procr']:>6.3f}", flush=True)
        runs.append(rows)
        _save(args.out, {"config": vars(args), "arm": "world", "runs": runs})
    return {"config": vars(args), "arm": "world", "seed_ids": _seeds(args),
            "runs": runs}


# ---------------------------------------------------------------------------

def _seeds(args) -> list[int]:
    """Which seeds this invocation should run.

    A sweep that is preempted halfway has already paid for the seeds it finished, so
    --seed-list lets the remainder run on a fresh box and be merged in by index rather
    than starting the whole sweep over.
    """
    if args.seed_list:
        return [int(x) for x in args.seed_list.split(",") if x.strip() != ""]
    return list(range(args.seeds))


def _save(path: str, obj: dict) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["surface", "world"], default="surface")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--block", type=int, default=4)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="subsample; smoke tests only")
    # run only these seeds, so a preempted sweep can be resumed without redoing the
    # seeds that already landed.  Results are merged by seed index afterwards.
    ap.add_argument("--seed-list", type=str, default="",
                    help="comma-separated seeds to run, e.g. '1,2'")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    args.out = args.out or f"results_realswap_{args.arm}.json"

    print(f"device {DEV}   arm {args.arm}   seeds {args.seeds}   epochs {args.epochs}")
    res = run_surface(args) if args.arm == "surface" else run_world(args)
    _save(args.out, res)

    if args.arm == "surface":
        print(f"\n{'dose':>6}{'input corr':>12}{'mutual-kNN':>18}{'Procrustes':>18}"
              f"{'acc A/B':>16}")
        ic, kn, pr = [], [], []
        for i, d in enumerate(DOSES):
            c = np.mean([r[i]["input_corr"] for r in res["runs"]])
            a = [r[i]["knn"] for r in res["runs"]]
            p = [r[i]["procr"] for r in res["runs"]]
            aa = np.mean([r[i]["acc_a"] for r in res["runs"]])
            ab = np.mean([r[i]["acc_b"] for r in res["runs"]])
            ic.append(c); kn.append(np.mean(a)); pr.append(np.mean(p))
            print(f"{d:>6.2f}{c:>12.4f}{f'{np.mean(a):.4f}±{np.std(a):.4f}':>18}"
                  f"{f'{np.mean(p):.3f}±{np.std(p):.3f}':>18}"
                  f"{f'{aa:.3f}/{ab:.3f}':>16}")
        if len(set(np.round(ic, 6))) > 1:
            print(f"\nr(input, kNN)        = {np.corrcoef(ic, kn)[0,1]:+.3f}")
            print(f"r(input, Procrustes) = {np.corrcoef(ic, pr)[0,1]:+.3f}")
    else:
        print(f"\n{'pair':<24}{'mutual-kNN':>18}{'Procrustes':>18}")
        for i in range(len(res["runs"][0])):
            nm = res["runs"][0][i]["pair"]
            a = [r[i]["knn"] for r in res["runs"]]
            p = [r[i]["procr"] for r in res["runs"]]
            print(f"{nm:<24}{f'{np.mean(a):.4f}±{np.std(a):.4f}':>18}"
                  f"{f'{np.mean(p):.3f}±{np.std(p):.3f}':>18}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

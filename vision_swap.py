"""The swap test on real pretrained VISION models.

This is the vision counterpart of text_swap.py, built to the same protocol so the two can
be read side by side:

    corpus        real ImageNet photographs (Imagenette), unmodified
    models        real pretrained checkpoints (DINOv2, CLIP), fine-tuned
    manipulation  a bijection applied to the surface, at a controlled dose
    competence    measured at every cell, matched between arms by symmetry

WHY SELF-SUPERVISED, AND NOT CLASSIFICATION
    The CIFAR-100 experiment fine-tuned with a supervised objective and hit a floor: two
    encoders trained on the SAME labels are compelled to make the same categories
    separable whatever the pixels look like, so part of their agreement is imposed by the
    supervision rather than inherited from the input.  That confound is what made the
    supervised result uninterpretable as a test of this paper's claim.

    The text arm never had it, because next-token prediction is self-supervised: there is
    no label structure held fixed across the two arms.  This file matches that.  Training
    is InfoNCE over two geometric views of the same photograph, so nothing external
    asserts which images belong together.  Real ImageNet labels are used ONLY afterwards,
    as a held-out linear probe measuring whether each arm still learned the world --
    the competence control, never the training signal.

    Augmentation is crop and horizontal flip only.  Colour jitter is deliberately
    excluded: colour is part of the manipulation, and augmenting it away would erase the
    very thing whose effect we are measuring.

THE MANIPULATION
    At dose `d`, a fraction of the image's patches is displaced by a fixed permutation,
    and those patches additionally get a channel permutation and negation drawn per patch
    position.  Both operations are bijections on {0..255} -- no rounding, no clipping --
    so the photograph's content is recoverable in full and the world each arm must learn
    is provably identical.  Only the surface moves.

    This composite is used rather than displacement alone because displacement alone
    merely REARRANGES patches: the colour histogram and the patch multiset survive it
    exactly (measured: 1.0000 at every dose), so a large part of the input's geometry
    would never be removed.  Adding the colour map drives the patch multiset to 0.0000
    and pixel correlation below the unrelated-photograph floor.

COMPETENCE IS MATCHED BY SYMMETRY
    At every dose BOTH arms get their own independently drawn transform of the same
    severity, so the two learning problems are statistically identical and neither arm is
    handed an easier world.  Probe accuracy is reported for both to confirm it.
    At d = 0 both transforms are the identity, which is the control.

Usage:
    python vision_swap.py --model facebook/dinov2-small
    python vision_swap.py --model facebook/dinov2-large --steps 400
"""

from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import metrics as M

DOSES = [0.0, 0.25, 0.5, 0.75, 1.0]
PERMS = list(itertools.permutations(range(3)))
NEGS = list(itertools.product([0, 1], repeat=3))
DEV = torch.device("cuda" if torch.cuda.is_available() else
                   ("mps" if torch.backends.mps.is_available() else "cpu"))


# ---------------------------------------------------------------------------
# real photographs
# ---------------------------------------------------------------------------

def load_imagenette(split: str, n: int, size: int = 224, root: str = "data") -> tuple:
    """Real, full-resolution ImageNet photographs with their real labels."""
    from torchvision import transforms
    from torchvision.datasets import Imagenette
    try:
        ds = Imagenette(root=root, split=split, size="320px", download=True)
    except RuntimeError:
        ds = Imagenette(root=root, split=split, size="320px", download=False)
    tf = transforms.Compose([transforms.Resize(size), transforms.CenterCrop(size)])
    n = min(n, len(ds))
    # an even stride over the split so every class is represented, rather than the
    # first n files, which are all one class
    idx = np.linspace(0, len(ds) - 1, n).astype(int)
    X = np.stack([np.asarray(tf(ds[i][0].convert("RGB")), dtype=np.uint8) for i in idx])
    y = np.array([ds[i][1] for i in idx])
    return X, y


# ---------------------------------------------------------------------------
# the surface transform
# ---------------------------------------------------------------------------

def make_transform(n_patches: int, dose: float, seed: int) -> dict:
    """A bijection over the surface at the requested dose.

    `dose` sets what fraction of patch positions are touched; touched positions are
    displaced by a single cycle (so every one of them genuinely moves) and are given a
    channel permutation + negation.  Untouched positions are left exactly alone.
    """
    rng = np.random.default_rng(seed)
    perm = np.arange(n_patches)
    pidx = np.zeros(n_patches, dtype=int)     # identity channel order
    nidx = np.zeros(n_patches, dtype=int)     # no negation
    k = int(round(dose * n_patches))
    if k >= 2:
        sel = rng.choice(n_patches, size=k, replace=False)
        perm[sel] = sel[np.roll(np.arange(k), 1)]
        pidx[sel] = rng.integers(0, len(PERMS), k)
        nidx[sel] = rng.integers(0, len(NEGS), k)
    return {"perm": perm, "pidx": pidx, "nidx": nidx}


def apply_transform(X: np.ndarray, t: dict, ps: int) -> np.ndarray:
    """Apply the bijection to a batch of HWC uint8 photographs."""
    perm, pidx, nidx = t["perm"], t["pidx"], t["nidx"]
    if (np.array_equal(perm, np.arange(len(perm))) and not pidx.any() and not nidx.any()):
        return X
    n, h, w, c = X.shape
    g = h // ps
    b = (X.reshape(n, g, ps, g, ps, c).transpose(0, 1, 3, 2, 4, 5)
          .reshape(n, g * g, ps, ps, c))
    b = b[:, perm].copy()                      # displace first
    for i in range(g * g):                     # then recolour, by destination position
        p, ng = PERMS[pidx[i]], NEGS[nidx[i]]
        blk = b[:, i][..., list(p)]
        for ch in range(3):
            if ng[ch]:
                blk[..., ch] = 255 - blk[..., ch]
        b[:, i] = blk
    return (b.reshape(n, g, g, ps, ps, c).transpose(0, 1, 3, 2, 4, 5)
             .reshape(n, h, w, c))


def _hist(X, bins=16):
    h = np.concatenate([np.stack([np.histogram(im[:, :, c], bins=bins,
                                               range=(0, 255))[0] for im in X])
                        for c in range(3)], 1).astype(np.float64)
    return h / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-9)


def input_sims(A: np.ndarray, B: np.ndarray, ps: int) -> dict:
    a = A.reshape(len(A), -1).astype(np.float64)
    b = B.reshape(len(B), -1).astype(np.float64)
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    d = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9
    ha, hb = _hist(A), _hist(B)
    n, h, w, c = A.shape
    g = h // ps
    def pset(X):
        t = (X.reshape(n, g, ps, g, ps, c).transpose(0, 1, 3, 2, 4, 5)
              .reshape(n, g * g, -1).astype(np.float64))
        return np.sort(t, 1).reshape(n, -1)
    return {"pixel_corr": float(np.mean((a * b).sum(1) / d)),
            "colour_hist": float(np.mean((ha * hb).sum(1))),
            "patch_multiset": float(np.mean(np.all(np.isclose(pset(A), pset(B)), axis=1)))}


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CLIP_MEAN = torch.tensor([0.4815, 0.4578, 0.4082]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.2686, 0.2613, 0.2758]).view(1, 3, 1, 1)


def _norm(X: np.ndarray, clip: bool) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(X)).permute(0, 3, 1, 2).float() / 255.0
    return (t - (CLIP_MEAN if clip else MEAN)) / (CLIP_STD if clip else STD)


def _load(repo: str):
    from transformers import CLIPVisionModel, AutoModel
    if "clip" in repo:
        return CLIPVisionModel.from_pretrained(repo), True
    return AutoModel.from_pretrained(repo), False


def _pool(out) -> torch.Tensor:
    """CLS token where available, mean-pooled patches otherwise."""
    h = out.last_hidden_state
    return h[:, 0] if h.dim() == 3 else h.flatten(1)


def _views(xb: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Two geometric views: random resized crop + horizontal flip.  No colour jitter --
    colour is part of the manipulation and must not be augmented away."""
    n, c, h, w = xb.shape
    s = float(torch.empty(1).uniform_(0.6, 1.0, generator=g).item())
    ch = max(8, int(h * s))
    top = int(torch.randint(0, h - ch + 1, (1,), generator=g).item())
    left = int(torch.randint(0, w - ch + 1, (1,), generator=g).item())
    v = xb[:, :, top:top + ch, left:left + ch]
    v = F.interpolate(v, size=(h, w), mode="bilinear", align_corners=False)
    if torch.rand(1, generator=g).item() < 0.5:
        v = torch.flip(v, dims=[3])
    return v.contiguous()


def finetune(repo: str, X: np.ndarray, steps: int, lr: float, bs: int, seed: int,
             temp: float = 0.2, ckpt: bool = False):
    """InfoNCE fine-tuning of a real pretrained encoder on the transformed photographs.

    `ckpt` trades compute for memory via gradient checkpointing.  A ViT-L sees 2*bs
    images per step (two views), which does not fit a 24GB card at bs=32 without it.
    Batch size is held IDENTICAL between the two arms of every dose, so it cannot bias
    the within-model dose-response; it does make absolute alignment values not strictly
    comparable ACROSS models, since InfoNCE difficulty depends on the number of
    negatives, and the per-model correlations are what we report.
    """
    torch.manual_seed(seed)
    m, clip = _load(repo)
    m = m.to(DEV)
    if ckpt:
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    dim = m.config.hidden_size
    head = nn.Sequential(nn.Linear(dim, 512), nn.GELU(), nn.Linear(512, 128)).to(DEV)
    Xt = _norm(X, clip)
    opt = torch.optim.AdamW(list(m.parameters()) + list(head.parameters()), lr=lr,
                            weight_decay=0.05)
    scaler = torch.amp.GradScaler(enabled=DEV.type == "cuda")
    g = torch.Generator().manual_seed(seed)
    m.train()
    for t in range(steps):
        idx = torch.randint(0, len(Xt), (bs,), generator=g)
        xb = Xt[idx].to(DEV)
        with torch.amp.autocast(DEV.type, dtype=torch.bfloat16,
                                enabled=DEV.type == "cuda"):
            z1 = F.normalize(head(_pool(m(pixel_values=_views(xb, g)))), dim=1)
            z2 = F.normalize(head(_pool(m(pixel_values=_views(xb, g)))), dim=1)
            logits = z1 @ z2.T / temp
            lbl = torch.arange(len(z1), device=DEV)
            loss = 0.5 * (F.cross_entropy(logits, lbl) +
                          F.cross_entropy(logits.T, lbl))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if t % 50 == 0:
            print(f"    step {t:4d} loss {loss.item():.4f}", flush=True)
    m.eval()
    return m, clip


@torch.no_grad()
def embed(m, X: np.ndarray, clip: bool, bs: int = 64) -> np.ndarray:
    Xt = _norm(X, clip)
    out = []
    for i in range(0, len(Xt), bs):
        with torch.amp.autocast(DEV.type, dtype=torch.bfloat16,
                                enabled=DEV.type == "cuda"):
            out.append(_pool(m(pixel_values=Xt[i:i + bs].to(DEV))).float().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def probe_acc(X: np.ndarray, y: np.ndarray, split: float = 0.5,
              seed: int = 0) -> float:
    """The competence control: a held-out linear probe for the REAL ImageNet classes.

    Labels appear here and nowhere else -- they never touch training, so they cannot
    impose shared structure the way the supervised CIFAR experiment did.

    The split is SHUFFLED, not contiguous.  Imagenette is stored in class order, so a
    contiguous split would train on one set of classes and test on a disjoint set, and
    report zero accuracy for a perfectly good encoder.
    """
    from sklearn.linear_model import LogisticRegression
    idx = np.random.default_rng(seed).permutation(len(X))
    ntr = int(len(X) * split)
    tr, te = idx[:ntr], idx[ntr:]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    clf = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1)
    clf.fit((X[tr] - mu) / sd, y[tr])
    return float(clf.score((X[te] - mu) / sd, y[te]))


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="facebook/dinov2-small")
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-eval", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--ckpt", action="store_true",
                    help="gradient checkpointing; needed for ViT-L on a 24GB card")
    ap.add_argument("--shared", action="store_true",
                    help="THE COMPETENCE CONTROL.  Both arms get the SAME transform "
                         "instead of independent draws.  Severity, task difficulty and "
                         "competence are therefore identical to the paired independent "
                         "run at the same dose; the only thing that changes is whether "
                         "the two arms were handed the same geometry.")
    ap.add_argument("--doses", type=str, default="",
                    help="comma-separated dose override, e.g. '0.75,1.0'")
    ap.add_argument("--rep", type=int, default=0,
                    help="replication index.  Offsets BOTH the transform draws and the "
                         "two initialisations, so repetitions vary everything that was "
                         "held fixed within a cell -- which draw of the bijection, and "
                         "which pair of inits.  rep 0 reproduces the original run.")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    tag = args.model.split("/")[-1]
    out_path = args.out or f"results_visionswap_{tag}.json"

    Xtr, ytr = load_imagenette("train", args.n_train)
    Xev, yev = load_imagenette("val", args.n_eval)
    npatch = (224 // args.patch) ** 2
    print(f"{len(Xtr)} train / {len(Xev)} eval real ImageNet photographs, "
          f"{npatch} patches\n", flush=True)

    rng = np.random.default_rng(0)
    floor = input_sims(Xev, Xev[rng.permutation(len(Xev))], args.patch)
    print(f"unrelated-photograph floor: pixel {floor['pixel_corr']:.4f}  "
          f"hist {floor['colour_hist']:.4f}", flush=True)

    doses = ([float(x) for x in args.doses.split(",") if x.strip()]
             if args.doses else DOSES)
    res = {"config": vars(args), "shared": args.shared, "floor": floor, "rows": []}
    for dose in doses:
        sa, sb = 1000 + 100 * args.rep, 2000 + 100 * args.rep
        ia, ib = 0 + 7 * args.rep, 31 + 7 * args.rep
        ta = make_transform(npatch, dose, seed=sa)
        # --shared hands BOTH arms the same bijection.  The two arms still differ in
        # initialisation and data order (finetune seeds ia and ib below), so alignment is
        # not identical by construction -- it has to be earned, exactly as at dose 0.
        tb = ta if args.shared else make_transform(npatch, dose, seed=sb)
        trA, evA = apply_transform(Xtr, ta, args.patch), apply_transform(Xev, ta, args.patch)
        trB, evB = apply_transform(Xtr, tb, args.patch), apply_transform(Xev, tb, args.patch)

        print(f"\n=== {tag} dose {dose:.2f} : arm A ===", flush=True)
        mA, clip = finetune(args.model, trA, args.steps, args.lr, args.bs, ia,
                            ckpt=args.ckpt)
        XA = embed(mA, evA, clip)
        del mA
        torch.cuda.empty_cache() if DEV.type == "cuda" else None
        print(f"=== {tag} dose {dose:.2f} : arm B ===", flush=True)
        mB, _ = finetune(args.model, trB, args.steps, args.lr, args.bs, ib,
                         ckpt=args.ckpt)
        XB = embed(mB, evB, clip)
        del mB
        torch.cuda.empty_cache() if DEV.type == "cuda" else None

        row = {"dose": dose, "shared": args.shared, "rep": args.rep}
        row.update(input_sims(evA, evB, args.patch))
        row.update({
            "probe_a": probe_acc(XA, yev),
            "probe_b": probe_acc(XB, yev),
            "knn": M.mutual_knn(XA, XB, args.k),
            "procr": M.procrustes_r2(XA, XB),
            "cka": M.cka(XA, XB),
            "shuffled": M.shuffled_null(XA, XB, k=args.k, reps=3)[0],
        })
        res["rows"].append(row)
        print(f"  -> input {row['pixel_corr']:.4f}  knn {row['knn']:.4f}  "
              f"procr {row['procr']:>6.3f}  probe {row['probe_a']:.3f}/{row['probe_b']:.3f}",
              flush=True)
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2)

    print(f"\n{'dose':>6}{'input':>9}{'kNN':>9}{'Procr':>9}{'CKA':>8}{'probe A/B':>14}")
    for r in res["rows"]:
        ab = f"{r['probe_a']:.3f}/{r['probe_b']:.3f}"
        print(f"{r['dose']:>6.2f}{r['pixel_corr']:>9.4f}{r['knn']:>9.4f}"
              f"{r['procr']:>9.3f}{r['cka']:>8.3f}{ab:>14}")
    ic = [r["pixel_corr"] for r in res["rows"]]
    kn = [r["knn"] for r in res["rows"]]
    pr = [r["procr"] for r in res["rows"]]
    print(f"\nr(input, kNN)        = {np.corrcoef(ic, kn)[0,1]:+.3f}")
    print(f"r(input, Procrustes) = {np.corrcoef(ic, pr)[0,1]:+.3f}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

"""Proof that the interventions destroy no information.

The whole argument rests on one claim: the manipulation REARRANGES the surface and
removes nothing.  If a reviewer doubts that, every downstream number is worthless -- a
collapse in alignment would just mean we broke the data.  So the claim is not asserted,
it is checked here, exactly, at every dose that appears in the paper.

What is checked
    vision   apply the patch transform, then apply its inverse, and require the result to
             be BYTE-IDENTICAL to the original uint8 photograph.  Displacement is a
             permutation; channel reordering is a permutation; negation is x -> 255 - x.
             All three are bijections on their domain and all three are exact on uint8 --
             no rounding, no clipping, no float round-trip anywhere.
    text     encipher with the word map, then encipher with its inverse, and require the
             result to equal the identity-ciphered corpus (which shares the same
             normalisation path, so the comparison isolates the cipher).

Also reported: the fraction of the surface actually changed at each dose, which is what
makes the dose ladder a ladder rather than a label.

Usage:  python verify_bijection.py
"""

from __future__ import annotations

import itertools
import re

import numpy as np

PERMS = list(itertools.permutations(range(3)))
NEGS = list(itertools.product([0, 1], repeat=3))
DOSES = [0.25, 0.5, 0.75, 1.0]


def _load(path: str, names: list[str]) -> dict:
    """Pull named functions out of a module without importing its torch-heavy body."""
    src = open(path).read()
    ns = {"np": np, "itertools": itertools, "re": re, "PERMS": PERMS, "NEGS": NEGS,
          "WORD": re.compile(r"[a-z']+")}
    for fn in names:
        m = re.search(r"^def " + fn + r"\(.*?(?=^def |\Z)", src, re.S | re.M)
        if m is None:
            raise SystemExit(f"could not find {fn}() in {path}")
        exec(m.group(0), ns)
    return ns


# ---------------------------------------------------------------------------
# vision
# ---------------------------------------------------------------------------

def vision_inverse(Y: np.ndarray, t: dict, ps: int) -> np.ndarray:
    """The exact inverse of apply_transform: undo the recolour, then the displacement."""
    perm, pidx, nidx = t["perm"], t["pidx"], t["nidx"]
    n, h, w, c = Y.shape
    g = h // ps
    b = (Y.reshape(n, g, ps, g, ps, c).transpose(0, 1, 3, 2, 4, 5)
          .reshape(n, g * g, ps, ps, c)).copy()
    for i in range(g * g):
        p, ng = PERMS[pidx[i]], NEGS[nidx[i]]
        blk = b[:, i].copy()
        for ch in range(3):
            if ng[ch]:
                blk[..., ch] = 255 - blk[..., ch]      # self-inverse
        b[:, i] = blk[..., np.argsort(list(p))]        # undo channel permutation
    out = np.empty_like(b)
    out[:, perm] = b                                   # undo displacement
    return (out.reshape(n, g, g, ps, ps, c).transpose(0, 1, 3, 2, 4, 5)
               .reshape(n, h, w, c))


def check_vision(ps: int = 16, n: int = 8) -> bool:
    ns = _load("vision_swap.py", ["make_transform", "apply_transform"])
    npatch = (224 // ps) ** 2
    X = np.random.default_rng(0).integers(0, 256, (n, 224, 224, 3)).astype(np.uint8)
    ok = True
    print("VISION  patch displacement + channel permutation + negation")
    print(f"  {'dose':>6}{'round-trip exact':>20}{'surface changed':>18}")
    for dose in DOSES:
        for seed in (1000, 2000):                       # both arms' draws
            t = ns["make_transform"](npatch, dose, seed=seed)
            A = ns["apply_transform"](X, t, ps)
            exact = np.array_equal(vision_inverse(A, t, ps), X)
            ok &= exact
            if seed == 1000:
                print(f"  {dose:>6.2f}{str(exact):>20}{(A != X).mean() * 100:>17.1f}%")
    return ok


# ---------------------------------------------------------------------------
# text
# ---------------------------------------------------------------------------

def check_text(vocab_size: int = 5000) -> bool:
    ns = _load("text_swap.py", ["cipher", "encipher"])
    rng = np.random.default_rng(0)
    # letters only: the corpus tokeniser is [a-z']+, so a synthetic vocabulary has to
    # live in that alphabet or it would not round-trip for reasons unrelated to the cipher
    az = "abcdefghijklmnopqrstuvwxyz"
    vocab = ["".join(az[(i // 26 ** p) % 26] for p in range(4)) for i in range(vocab_size)]
    assert len(set(vocab)) == vocab_size
    passages = [" ".join(rng.choice(vocab, 80)) for _ in range(64)]
    base = ns["encipher"](passages, {})                 # identity: same normalisation
    ok = True
    print("\nTEXT  word-type derangement over the top-5000 forms")
    print(f"  {'dose':>6}{'round-trip exact':>20}{'surface changed':>18}")
    for dose in DOSES:
        for seed in (1000, 2000):
            cmap = ns["cipher"](vocab, dose, seed=seed)
            inv = {v: k for k, v in cmap.items()}
            if len(inv) != len(cmap):                   # not injective => not a bijection
                print(f"  dose {dose}: cipher is NOT injective")
                return False
            enc = ns["encipher"](passages, cmap)
            exact = ns["encipher"](enc, inv) == base
            ok &= exact
            if seed == 1000:
                moved = np.mean([a != b for p, q in zip(base, enc)
                                 for a, b in zip(p.split(), q.split())])
                print(f"  {dose:>6.2f}{str(exact):>20}{moved * 100:>17.1f}%")
    return ok


def main() -> None:
    v = check_vision()
    t = check_text()
    print()
    if v and t:
        print("PASS - every intervention is exactly invertible at every dose.")
        print("       No information is destroyed; the surface is only rearranged.")
    else:
        raise SystemExit("FAIL - an intervention was not invertible. "
                         "Do not report downstream numbers until this passes.")


if __name__ == "__main__":
    main()

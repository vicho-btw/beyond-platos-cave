"""Alignment metrics, ground-truth latent probes, and the mediation test.

Everything here is numpy so it runs without touching the training stack.

The one non-standard piece is `mediated_alignment`: alignment between two representations
after linearly projecting out the part of each that the true latents explain.  Model-model
alignment is a shadow; what PRH actually claims is convergence *on the world*, and with
manufactured worlds you can check whether the aligned subspace is the latent subspace
instead of inferring it.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# alignment
# ---------------------------------------------------------------------------


def _l2(X: np.ndarray) -> np.ndarray:
    X = X - X.mean(0, keepdims=True)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-8)


def knn_sets(X: np.ndarray, k: int) -> np.ndarray:
    """(n, k) indices of each row's k nearest neighbours by cosine distance, self excluded."""
    S = _l2(X) @ _l2(X).T
    np.fill_diagonal(S, -np.inf)
    return np.argpartition(-S, kth=k - 1, axis=1)[:, :k]


def mutual_knn(X: np.ndarray, Y: np.ndarray, k: int = 10) -> float:
    """Huh et al. mutual-kNN alignment on paired rows.  Chance is roughly k/(n-1)."""
    assert X.shape[0] == Y.shape[0]
    a, b = knn_sets(X, k), knn_sets(Y, k)
    hits = [len(set(a[i]).intersection(b[i])) for i in range(X.shape[0])]
    return float(np.mean(hits) / k)


def mutual_knn_chance(n: int, k: int) -> float:
    """Expected mutual-kNN for independent random neighbour sets."""
    return k / (n - 1)


def _pca(X: np.ndarray, ntr: int, q: int) -> np.ndarray:
    """Project onto the top-q principal directions fitted on the training rows only."""
    if X.shape[1] <= q:
        return X
    Xc = X - X[:ntr].mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc[:ntr], full_matrices=False)
    return Xc @ Vt[:q].T


def procrustes_r2(X: np.ndarray, Y: np.ndarray, split: float = 0.7,
                  max_dim: int = 256, scale: bool = False) -> float:
    """Held-out R^2 of the best *rotation* taking one representation onto the other.

    mutual-kNN asks a weak question -- do the two spaces agree about who is near whom.  It is
    already invariant to rotation and rescaling, which is why it is the natural currency for
    a claim about relative geometry.  This asks the strong version: is one space literally
    the other one turned around?  Fit an orthogonal map on a training split, score it on
    held-out rows.  1.0 means the geometries are the same object in different coordinates;
    0.0 means the rotation explains nothing.

    Both spaces are first projected onto their leading `max_dim` principal directions, fitted
    on the training rows only.  This is not cosmetic: without it, a raw-pixel space would
    require an orthogonal fit in 12,288 dimensions from a few thousand rows -- massively
    underdetermined, and an SVD nobody wants to wait for.  The reported quantity is therefore
    "same geometry up to rotation, within the leading subspace", and should be described that
    way rather than as an unrestricted Procrustes fit.

    `scale` adds the uniform scale factor of classical Procrustes analysis, fitted on the
    training rows like the rotation.  It is OFF by default so that every number already
    reported keeps its meaning.  It matters only when the two spaces have very different
    SPECTRA: a pure rotation must then move X's variance into directions where Y has
    little, and the held-out residual can exceed Y's own norm, which drives R^2 below
    zero.  That is a failure of the fit family, not a measurement of the geometry, and it
    shows up between architectures whose feature scales differ (a pooled ResNet against a
    ViT CLS token).  Calibration check: for two independent spaces the unscaled form
    returns about -1 and the scaled form about 0, while both return 1.0 for a pure
    rotation.  Turn it on when comparing across architectures; leave it off within a
    family.
    """
    n = X.shape[0]
    ntr = int(n * split)
    q = min(X.shape[1], Y.shape[1], max_dim, ntr // 4)
    X, Y = _pca(X, ntr, q), _pca(Y, ntr, q)
    Xc = X - X[:ntr].mean(0, keepdims=True)
    Yc = Y - Y[:ntr].mean(0, keepdims=True)
    Xc = Xc / np.linalg.norm(Xc[:ntr], "fro")
    Yc = Yc / np.linalg.norm(Yc[:ntr], "fro")
    U, S, Vt = np.linalg.svd(Xc[:ntr].T @ Yc[:ntr], full_matrices=False)
    R = U @ Vt
    s = (float(S.sum()) / max(np.linalg.norm(Xc[:ntr], "fro") ** 2, 1e-12)
         if scale else 1.0)
    resid = np.linalg.norm(s * (Xc[ntr:] @ R) - Yc[ntr:], "fro") ** 2
    return float(1.0 - resid / max(np.linalg.norm(Yc[ntr:], "fro") ** 2, 1e-12))


def cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA.  Reported alongside mutual-kNN because the two fail differently."""
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    xty = np.linalg.norm(X.T @ Y, "fro") ** 2
    xx = np.linalg.norm(X.T @ X, "fro")
    yy = np.linalg.norm(Y.T @ Y, "fro")
    return float(xty / max(xx * yy, 1e-12))


# ---------------------------------------------------------------------------
# ground-truth latent probes
# ---------------------------------------------------------------------------


def onehot(idx: np.ndarray, card: int) -> np.ndarray:
    out = np.zeros((idx.shape[0], card), dtype=np.float64)
    out[np.arange(idx.shape[0]), idx] = 1.0
    return out


def latent_design(z: np.ndarray, cards: list[int]) -> np.ndarray:
    """(n, K, F) integer latents -> (n, sum_k sum_f card_f) one-hot design matrix."""
    n, K, F = z.shape
    cols = [onehot(z[:, k, f], cards[f]) for k in range(K) for f in range(F)]
    return np.concatenate(cols, axis=1)


def _ridge_fit(A: np.ndarray, B: np.ndarray, lam: float) -> np.ndarray:
    G = A.T @ A + lam * np.eye(A.shape[1])
    return np.linalg.solve(G, A.T @ B)


def probe_accuracy(
    X: np.ndarray, z: np.ndarray, cards: list[int], lam: float = 1.0, split: float = 0.7
) -> dict[str, float]:
    """Held-out linear decodability of each latent factor from a representation.

    Ridge to one-hot targets, argmax readout.  Reported per factor, averaged over object
    slots, next to the majority-class baseline for that factor.
    """
    n, K, F = z.shape
    ntr = int(n * split)
    Xtr, Xte = X[:ntr], X[ntr:]
    Xtr = np.concatenate([Xtr, np.ones((Xtr.shape[0], 1))], 1)
    Xte = np.concatenate([Xte, np.ones((Xte.shape[0], 1))], 1)

    out: dict[str, float] = {}
    for f in range(F):
        accs = []
        for k in range(K):
            ytr, yte = z[:ntr, k, f], z[ntr:, k, f]
            W = _ridge_fit(Xtr, onehot(ytr, cards[f]), lam)
            accs.append(float((np.argmax(Xte @ W, 1) == yte).mean()))
        out[f"f{f}"] = float(np.mean(accs))
        out[f"f{f}_chance"] = 1.0 / cards[f]
    return out


# ---------------------------------------------------------------------------
# the mediation test
# ---------------------------------------------------------------------------


def probe_one(X: np.ndarray, y: np.ndarray, card: int, lam: float = 1.0,
              split: float = 0.7) -> float:
    """Held-out accuracy of a ridge readout for a single categorical target."""
    n = X.shape[0]
    ntr = int(n * split)
    A = np.concatenate([X, np.ones((n, 1))], 1)
    W = _ridge_fit(A[:ntr], onehot(y[:ntr], card), lam)
    return float((np.argmax(A[ntr:] @ W, 1) == y[ntr:]).mean())


def residualize(X: np.ndarray, D: np.ndarray, lam: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Split X into (latent-explained, latent-orthogonal) parts via ridge on design D."""
    D = np.concatenate([D, np.ones((D.shape[0], 1))], 1)
    W = _ridge_fit(D, X, lam)
    fit = D @ W
    return fit, X - fit


def mediated_alignment(
    X: np.ndarray, Y: np.ndarray, D: np.ndarray, k: int = 10, lam: float = 1.0
) -> dict[str, float]:
    """Alignment on the full, latent-explained, and latent-orthogonal components.

    Reading:
      residual alignment ~ chance  -> the convergence IS convergence on world structure
      residual alignment >> chance -> the models agree on something that is not the world

    Caveat, verified numerically: when a representation is almost exactly in the span of D
    (var_explained > ~0.99) the residual is nothing but ridge shrinkage error, which is
    itself a deterministic function of D, and the residual alignment is meaningless -- it
    can even exceed the full alignment.  Read `knn_residual` only when `var_explained_*`
    leaves real variance behind.
    """
    Xf, Xr = residualize(X, D, lam)
    Yf, Yr = residualize(Y, D, lam)
    n = X.shape[0]
    return {
        "knn_full": mutual_knn(X, Y, k),
        "knn_latent": mutual_knn(Xf, Yf, k),
        "knn_residual": mutual_knn(Xr, Yr, k),
        "knn_chance": mutual_knn_chance(n, k),
        "cka_full": cka(X, Y),
        "cka_latent": cka(Xf, Yf),
        "cka_residual": cka(Xr, Yr),
        "var_explained_x": float(1.0 - Xr.var() / max(X.var(), 1e-12)),
        "var_explained_y": float(1.0 - Yr.var() / max(Y.var(), 1e-12)),
    }


# ---------------------------------------------------------------------------
# nulls
# ---------------------------------------------------------------------------


def shuffled_null(X: np.ndarray, Y: np.ndarray, k: int = 10, reps: int = 10, seed: int = 0):
    """Destroy the pairing, keep both geometries.  The floor any claim must clear."""
    rng = np.random.default_rng(seed)
    vals = [mutual_knn(X, Y[rng.permutation(Y.shape[0])], k) for _ in range(reps)]
    return float(np.mean(vals)), float(np.std(vals))

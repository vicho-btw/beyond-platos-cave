# Pre-registration: representation-to-input grounding, frozen against trained

Committed 2026-08-15T19:14:33Z (13:14 CST, Monterrey). Written before the measurement is
run. Both outcomes are explicable after the fact, which is why the predictions are recorded
first.

---

## 0. The finding that forced this document to be rewritten

The experiment this replaces was going to measure each arm's alignment to *its own* input,
on the expectation that the two arms have different input geometries and that training moves
each arm toward or away from the one it was handed. That measurement is not available,
because the premise is false.

The vision transform is a patch displacement composed with per-position channel permutation
and negation. On the flattened image this is

    T(x) = s ⊙ Px + c

where `P` permutes coordinates, `s` is ±1 per coordinate and `c` is 255 on the negated
coordinates. The same `T` is applied to every image in the set. The text cipher is a
single-cycle derangement over word types, which on bag-of-words vectors is the same form
with `s = 1` and `c = 0`.

`metrics.knn_sets` column-centres before taking cosines. The column mean of the transformed
set is `s ⊙ P(μ) + c`, so a centred transformed row is `s ⊙ P(x − μ) = Q(x − μ)` with
`Q = diag(s)P` orthogonal. Cosines between centred rows are unchanged, and so is every
nearest-neighbour set.

**The two arms are handed inputs whose relational geometry is identical — not similar,
identical — at every dose, under the same metric used to score the models.** Verified
numerically by `input_geometry.py`; exact in exact arithmetic, so any departure is float32
tie-breaking.

What the recoding destroys is per-item *correspondence*: how much arm A's copy of item *i*
resembles arm B's copy of item *i*. That is what `pixel_corr` and `word_similarity` measure,
and it is the axis every dose–response in the paper is plotted against. Correspondence goes
to zero. Geometry does not move.

Three numbers, DINOv2-S at full dose:

| quantity | value |
|---|---|
| input geometry, arm A vs arm B (mutual-kNN) | 1.0000 |
| frozen representations, arm A vs arm B | 0.1675 |
| trained representations, arm A vs arm B | 0.4448 |

### What this does to the paper's claim

It strengthens the falsification and breaks the explanation.

*Strengthens:* the strong PRH is handed a case better than the paper claimed. The two arms
receive not merely the same recoverable information but inputs of provably identical
relational geometry, and their representations still disagree. Representation-independent
convergence fails in a sharper form.

*Breaks:* "models inherit the geometry of their inputs" cannot be the mechanism, because
the inputs' geometries are the same object and the models' are not. Nothing about the data's
relational structure differs between arms. What differs is the coordinate system — which
position carries which content — and what the model is bound to is the fixed map from
coordinates to features that its architecture and pretraining installed. The divergence is a
property of the encoder, not of the data.

This is the same thing the step-zero run pointed at from the other side. Frozen 0.1675 is
pure position-boundness: a fixed function reading scrambled coordinates. Training to 0.4448
is the encoder partially escaping its own coordinate system.

### What this does to the stated prediction

Vicente's prediction is that after training the arms become more correlated to their inputs
*and less correlated to each other*. The second half is not merely contradicted by DINOv2-S
(0.1675 → 0.4448). It is close to structurally unavailable under this design: there is one
input geometry, not two, so moving toward "their inputs" is moving toward each other. The
two halves of the prediction are in tension with each other before any data arrives.

The prediction can only be rescued if "correlated to their inputs" is read as correspondence
rather than geometry — a per-item measure, representation *i* against input *i*. That is a
coherent quantity, but it is not a geometric one and it cannot be measured with mutual-kNN.
It is recorded here as a separate, unrun question rather than folded into this test.

---

## 1. What is measured

For each checkpoint, each dose, each arm, and each of the frozen and trained conditions:

    G = mutual-kNN( representation of the arm's evaluation set,
                    raw input of the arm's evaluation set )

Input side is flattened raw pixels for vision and the fixed-column bag-of-words matrix for
text — the same objects `input_geometry.py` uses. Because that geometry is arm-invariant and
dose-invariant, `G` has a single fixed target across the entire design. That is what makes
the comparison legible: one moving quantity, one fixed reference.

Mutual-kNN, `k = 10`, `metrics.knn_sets`. Not Procrustes: it compares spaces of very
different dimension and spectrum, which is where the Procrustes column already misbehaves on
DINOv2-L.

## 2. What is not claimed about the absolute value

`G` has a low ceiling for reasons that have nothing to do with the hypothesis. A DINOv2
embedding does not order photographs the way raw-pixel cosine does, and should not. `G` at
dose 0 will be well below 1 in every cell.

The reported quantity is therefore not `G` but two contrasts:

- **`G_trained − G_frozen` at matched dose and checkpoint.** Same input, same reference,
  same evaluation set; the only difference is 300 steps.
- **`G(dose) / G(0)` within each condition.** How much of a condition's own grounding
  survives the recoding.

A raw `G` of 0.2 is not reported as evidence of anything.

## 3. Predictions, committed

**P1 — frozen.** `G_frozen` falls with dose, in every cell. A fixed encoder reading a
scrambled coordinate system loses the input's ordering. Confidence: high. If this fails, the
step-zero interpretation of 0.1675 is wrong and the rest of this document is void.

**P2 — trained, the discriminating one.** `G_trained > G_frozen` at matched dose, in the
majority of dosed cells, with the gap widening as dose rises.

  - If P2 holds: adaptation recovers the input's own relational structure, and the cross-arm
    convergence already measured (0.1675 → 0.4448) is *entailed by* that recovery rather than
    independent evidence for it. Two arms approaching one fixed target approach each other.
    The paper reports one mechanism, not two, and the honest statement is that
    encoding-invariance is achieved by re-grounding in a geometry both arms were always
    given.
  - If P2 fails — `G_trained ≤ G_frozen` while cross-arm alignment still rises — then the
    arms converge on something *not* present in the input's metric structure. That is the
    genuinely Platonic outcome, it is the one this design was built to be able to see, and
    it would be the most interesting result in the paper. It is recorded here as a live
    possibility, not a strawman.

**P3 — modality.** Text `G` behaves differently from vision `G`, because the text arm's
grounding reference is bag-of-words while the model reads token sequences whose segmentation
the cipher changes. No direction is predicted. Recorded so that a post-hoc modality story
cannot be told as though it had been anticipated.

**P4 — the residual is not competence.** In cells where `G_trained > G_frozen`, the shared-
versus-independent residual at full dose (0.4448 against 0.5870 on DINOv2-S) does not close
as `G` rises. If it does close proportionally, grounding explains the residual too and the
"unexplained residual" framing goes.

## 4. Stopping rule

All eight step-zero checkpoints, all five doses, both conditions. No cell is dropped for
being inconvenient. If a checkpoint fails to produce a frozen baseline, its trained cell is
excluded from the summary and named in the text as excluded.

## 5. What would make this test uninformative

Recorded in advance so it is not discovered as an excuse later:

- If `G` is at or below its shuffled null in every condition, the measure has no dynamic
  range against these representations and nothing is learned. Report and abandon.
- If `G_frozen` at dose 0 already differs by more than a factor of two across checkpoints,
  the cells are not comparable and only within-checkpoint contrasts may be reported.

## 6. Files

- `input_geometry.py` — establishes the arm-invariance of input geometry. No GPU.
- `step_zero.py` — frozen representations, already logging kNN, CKA and Procrustes.
- `step0_table.py` — frozen-versus-trained comparison on all three measures; emits
  `paper/tab_step0.tex` and `paper/tab_step0_global.tex`.
- The grounding measurement itself is not yet written. It is written after this file is
  committed, not before.

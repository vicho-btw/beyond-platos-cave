# Beyond Plato's Cave: Models Inherit the Encoding, Not the Information

Code, data and paper source for a test of the Platonic Representation Hypothesis
([Huh et al., 2024](https://arxiv.org/abs/2405.07987)).

**Paper:** [`paper/paper.pdf`](paper/paper.pdf) · **Pre-registration:**
[`PREREGISTRATION-grounding.md`](PREREGISTRATION-grounding.md)

---

## The question

The Platonic Representation Hypothesis explains representational convergence by appeal to a
shared reality. That commits it to *representation independence*: a lossless recoding of the
inputs should not systematically redirect the geometry a model learns.

The difficulty is that on any natural corpus, data-overlap and world-overlap cannot be varied
independently. Two samples that overlap in world content also overlap in surface statistics.
This is an identification problem, and no amount of further observation resolves it. It needs
an intervention.

## The instrument

We recode the inputs with a bijection: a word-type derangement on WikiText-103, and a patch
displacement with per-position channel permutation and negation on Imagenette. Every transform
passes a byte-exact inverse check before any model loads
([`verify_bijection.py`](verify_bijection.py)).

The instrument preserves **more than the hypothesis requires**, and that is what lets it decide
anything:

| preserved | how |
|---|---|
| the information | bijection, byte-exact inverse |
| the inputs' relational geometry | the transforms are coordinate permutations with sign flips, so after column centring they act as orthogonal maps |

The second property is proved and then measured
([`input_geometry.py`](input_geometry.py)): input-space mutual-*k*NN between the two arms is
**1.0000 at every vision dose** and 0.9998–1.0000 in text, while per-item *correspondence* over
the same cells falls to 0.0017 and 0.1255.

So the two arms are handed datasets carrying the same information, arranged in the same
relational geometry. What differs is only **coordinate assignment** — which position in the
input carries which content.

## What happens

Learned local geometry moves anyway, and returns when the encoding is shared:

- Under independently drawn recodings, mutual-*k*NN tracks correspondence at +0.963 to +0.977
  in text and +0.855 to +0.988 in vision.
- Holding severity fixed and giving both arms **one shared recoding** raises alignment in all
  14 cells — recovering a mean 88% of the decline in text and 42% in vision — while held-out
  loss or probe accuracy is equal or worse in 13.

A frozen-checkpoint baseline ([`step_zero.py`](step_zero.py)) then locates the effect, and
costs the paper a claim:

- The dose correlations **reproduce with no training at all**, at +0.970 to +0.997, at or above
  the trained correlation in 8 of 9 configurations. They show that representation follows
  encoding, not that adaptation is where it happens.
- Adaptation in fact works *against* the effect, raising alignment between differently encoded
  arms in 35 of 36 dosed cells.
- What is inherited is the residue adaptation fails to remove: 76% of the imposed difference
  persists in text, 3–17% in vision.

Alignment stays 29 to 89 times its shuffled null throughout, so what a lossless recoding
redirects is local neighbourhood identity, not all shared structure.

## Why the result JSONs are committed

`results_*.json` are in version control on purpose. They are the evidence behind every number
in the paper, they total a few hundred kilobytes, and every table is generated from them by
script. A table that cannot be traced back to the run that produced it is not reproducible.

Nothing in the paper's tables is typed by hand.

## Layout

```
metrics.py               mutual-kNN, linear CKA, Procrustes R^2, shuffled null
verify_bijection.py      byte-exact inverse check; runs before any model loads
text_swap.py             text arm: word-type derangement, Qwen2.5, LoRA or full FT
vision_swap.py           vision arm: patch/channel bijection, DINOv2 and CLIP, InfoNCE
real_swap.py             the supervised CIFAR-100 boundary experiment
step_zero.py             frozen-checkpoint baseline; no training, forward passes only
input_geometry.py        what the recoding preserves vs. what it removes
step0_table.py           frozen-vs-trained comparison on all three measures
tables_real.py           table generators, straight from the result JSONs
tables_paper.py          writes paper/tab_*.tex
paper/                   LaTeX source, generated tables, figure, compiled PDF
```

The `--shared` flag on `text_swap.py` and `vision_swap.py` selects the fixed-severity control:
both arms get the same recoding instead of independent draws.

## Reproducing

Requires `torch`, `torchvision`, `transformers`, `peft`, `datasets`, `scikit-learn`, `numpy`,
`matplotlib`. WikiText-103 and Imagenette download on first use.

```bash
# CPU only, no model: the geometry-vs-correspondence measurement
python input_geometry.py --arm both

# CPU only: regenerate every table from the committed results
python tables_paper.py && python step0_table.py

# GPU: one dose sweep (about 40 min on an L4)
python vision_swap.py --model facebook/dinov2-small
python vision_swap.py --model facebook/dinov2-small --shared --doses 0.75,1.0

# GPU: the frozen baseline, forward passes only
python step_zero.py --arm vision
```

The reported experiments used roughly 24 GPU-hours on NVIDIA L4 hardware, plus about one hour
for the frozen baseline.

Build the paper with [Tectonic](https://tectonic-typesetting.github.io/):

```bash
cd paper && tectonic paper.tex
```

## Scope

The self-supervised experiments begin from shared pretrained checkpoints and adapt for about
300 steps. They establish representation dependence during adaptation, **not** during
independent pretraining at scale. The text arm uses one model family and therefore one
tokenizer. The falsification is metric-specific: local neighbourhood geometry is redirected,
while global CKA stays high — and in text it stays high without any training at all.

These limits are stated in the paper rather than worked around.

## Citation

```bibtex
@misc{gallardo2026cave,
  title  = {Beyond Plato's Cave: Models Inherit the Encoding, Not the Information},
  author = {Vicente Gallardo},
  year   = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE).

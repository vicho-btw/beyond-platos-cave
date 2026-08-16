"""The swap test on real text, with real models.

The corpus is WikiText-103 -- real Wikipedia prose, unmodified.  The models are real
pretrained Qwen2.5 checkpoints.  The manipulation is a bijection applied to the corpus.

THE MANIPULATION
    A fraction `d` of the corpus's most frequent word types is deranged: `king` is
    written `table`, `table` is written `lamp`, and so on around a cycle.  The map is
    one-to-one over the words it touches, so the text still says exactly what it said --
    every distinction the original drew, the ciphered version draws too, under different
    names.  What changes is only which surface form carries which meaning.

    This is the same manipulation as the vision arm's pixel-block permutation, moved to
    language, and it is also the literal form of the intuition "call the dogs cats".  On
    the SURFACE axis that intuition has teeth: the world the text describes is fixed by
    construction, so any movement in representation geometry has nowhere to come from
    except the change in surface.

    Word-level rather than token-id-level substitution is deliberate.  Permuting
    tokeniser ids would leave the model's embedding table pointing at the wrong rows,
    which LoRA (which does not train embeddings) could never repair, and the result
    would measure an artefact of the adapter rather than a property of representation.
    Substituting real words for real words keeps every surface form inside the model's
    existing vocabulary, so the comparison is about geometry and not about plumbing.

COMPETENCE IS MATCHED BY SYMMETRY
    At every dose both models are fine-tuned on their OWN independently drawn cipher of
    the same severity.  The two learning problems are statistically identical -- same
    number of words displaced, same corpus, same length -- so neither model is handed an
    easier world.  Held-out language-modelling loss is reported per model to confirm it.
    At d = 0 both ciphers are the identity, which is the control.

WHAT THE TWO HYPOTHESES PREDICT
    The world is provably constant across the whole sweep.  A Platonic account therefore
    predicts representation similarity stays flat as the dose rises.  The account under
    test predicts it falls with the surface, and falls in proportion.

Usage:
    python text_swap.py --model Qwen/Qwen2.5-0.5B --mode full
    python text_swap.py --model Qwen/Qwen2.5-7B   --mode lora
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter

import numpy as np
import torch

import metrics as M

DOSES = [0.0, 0.25, 0.5, 0.75, 1.0]
WORD = re.compile(r"[a-z']+")


# ---------------------------------------------------------------------------
# real corpus
# ---------------------------------------------------------------------------

def load_wikitext(n_train: int, n_eval: int, min_words: int = 40) -> tuple:
    """Real Wikipedia passages, lower-cased and otherwise untouched.

    Lower-casing is applied to BOTH arms identically and before any cipher, so it cannot
    favour either side; it exists only so that the cipher's word map is unambiguous.
    """
    from datasets import load_dataset
    # current `datasets` requires the namespace; the bare name is kept as a fallback for
    # older installs
    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train",
                          streaming=True)
    except Exception:
        ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train",
                          streaming=True)
    passages = []
    want = n_train + n_eval
    for row in ds:
        t = row["text"].strip()
        if not t or t.startswith("="):
            continue
        t = t.lower()
        if len(t.split()) < min_words:
            continue
        passages.append(" ".join(t.split()[:120]))
        if len(passages) >= want:
            break
    return passages[:n_train], passages[n_train:n_train + n_eval]


def build_vocab(passages: list[str], top: int) -> list[str]:
    """The `top` most frequent word types -- the surface forms the cipher may touch."""
    c = Counter()
    for p in passages:
        c.update(WORD.findall(p))
    return [w for w, _ in c.most_common(top)]


def cipher(vocab: list[str], dose: float, seed: int) -> dict:
    """A derangement over `dose` of the vocabulary: every touched word maps to a
    DIFFERENT real word, and the map is one-to-one, so it is exactly invertible."""
    k = int(round(dose * len(vocab)))
    if k < 2:
        return {}
    rng = np.random.default_rng(seed)
    picked = list(rng.choice(len(vocab), size=k, replace=False))
    rolled = picked[1:] + picked[:1]          # a single cycle: no word maps to itself
    return {vocab[a]: vocab[b] for a, b in zip(picked, rolled)}


def encipher(passages: list[str], cmap: dict) -> list[str]:
    if not cmap:
        return passages
    def sub(m):
        return cmap.get(m.group(0), m.group(0))
    return [WORD.sub(sub, p) for p in passages]


def word_similarity(a: list[str], b: list[str]) -> float:
    """Input-side similarity: mean per-passage bag-of-words cosine between the two
    surfaces of the SAME underlying passage.  The language analogue of pixel
    correlation."""
    out = []
    for pa, pb in zip(a, b):
        ca, cb = Counter(WORD.findall(pa)), Counter(WORD.findall(pb))
        shared = set(ca) & set(cb)
        num = sum(ca[w] * cb[w] for w in shared)
        den = (np.sqrt(sum(v * v for v in ca.values())) *
               np.sqrt(sum(v * v for v in cb.values())) + 1e-9)
        out.append(num / den)
    return float(np.mean(out))


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def finetune(repo: str, texts: list[str], mode: str, steps: int, lr: float, bs: int,
             seed: int, maxlen: int = 160):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(repo)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    m = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=dt).to(dev)
    if mode == "lora":
        from peft import LoraConfig, get_peft_model
        m = get_peft_model(m, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    m.gradient_checkpointing_enable()
    m.train()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr)
    g = torch.Generator().manual_seed(seed)
    for t in range(steps):
        idx = torch.randint(0, len(texts), (bs,), generator=g).tolist()
        b = tok([texts[i] for i in idx], return_tensors="pt", padding=True,
                truncation=True, max_length=maxlen).to(dev)
        out = m(**b, labels=b["input_ids"])
        out.loss.backward()
        opt.step()
        opt.zero_grad()
        if t % 50 == 0:
            print(f"    step {t:4d} loss {out.loss.item():.4f}", flush=True)
    m.eval()
    return m, tok


@torch.no_grad()
def embed(m, tok, texts: list[str], layer_frac: float = 0.6, bs: int = 16,
          maxlen: int = 160) -> np.ndarray:
    dev = next(m.parameters()).device
    pick = max(1, int(m.config.num_hidden_layers * layer_frac))
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True,
                max_length=maxlen).to(dev)
        h = m(**b, output_hidden_states=True).hidden_states[pick]
        mask = b["attention_mask"][..., None].to(h.dtype)
        out.append(((h * mask).sum(1) / mask.sum(1).clamp(min=1)).float().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


@torch.no_grad()
def lm_loss(m, tok, texts: list[str], bs: int = 16, maxlen: int = 160) -> float:
    """The competence control: how well does this model model ITS OWN surface?"""
    dev = next(m.parameters()).device
    tot, n = 0.0, 0
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True,
                max_length=maxlen).to(dev)
        tot += float(m(**b, labels=b["input_ids"]).loss) * len(b["input_ids"])
        n += len(b["input_ids"])
    return tot / n


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--mode", type=str, default="full", choices=["full", "lora"])
    ap.add_argument("--n-train", type=int, default=8000)
    ap.add_argument("--n-eval", type=int, default=1024)
    ap.add_argument("--vocab", type=int, default=5000)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--shared", action="store_true",
                    help="THE COMPETENCE CONTROL.  Both models are fine-tuned on the "
                         "SAME cipher instead of independent ones.  Cipher severity -- "
                         "and so language-modelling difficulty and final loss -- is "
                         "identical to the paired independent run at the same dose; the "
                         "only thing that changes is whether the two models were handed "
                         "the same geometry.")
    ap.add_argument("--doses", type=str, default="",
                    help="comma-separated dose override, e.g. '0.75,1.0'")
    ap.add_argument("--rep", type=int, default=0,
                    help="replication index.  Offsets BOTH the cipher draws and the two "
                         "initialisations, so repetitions vary everything that was held "
                         "fixed within a cell -- which derangement, and which pair of "
                         "inits.  rep 0 reproduces the original run.")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    lr = args.lr or (2e-4 if args.mode == "lora" else 1e-5)
    tag = args.model.split("/")[-1] + "-" + args.mode
    out_path = args.out or f"results_textswap_{tag}.json"

    tr, ev = load_wikitext(args.n_train, args.n_eval)
    vocab = build_vocab(tr, args.vocab)
    print(f"corpus {len(tr)} train / {len(ev)} eval passages; cipher vocabulary "
          f"{len(vocab)} word types", flush=True)

    # how similar are two UNRELATED real passages?  the floor the dose ladder is read
    # against -- without it, a small number at full dose means nothing
    rng = np.random.default_rng(0)
    floor = word_similarity(ev, [ev[i] for i in rng.permutation(len(ev))])
    print(f"unrelated-passage word-similarity floor: {floor:.4f}", flush=True)

    doses = ([float(x) for x in args.doses.split(",") if x.strip()]
             if args.doses else DOSES)
    res = {"config": vars(args), "shared": args.shared, "lr": lr,
           "floor": floor, "rows": []}
    for dose in doses:
        sa, sb = 1000 + 100 * args.rep, 2000 + 100 * args.rep
        ia, ib = 0 + 7 * args.rep, 31 + 7 * args.rep
        ca = cipher(vocab, dose, seed=sa)
        # --shared hands BOTH models the same cipher.  They still differ in
        # initialisation and data order (finetune seeds ia and ib below), so alignment is
        # not identical by construction -- it has to be earned, exactly as at dose 0.
        cb = ca if args.shared else cipher(vocab, dose, seed=sb)
        trA, evA = encipher(tr, ca), encipher(ev, ca)
        trB, evB = encipher(tr, cb), encipher(ev, cb)

        print(f"\n=== {tag} dose {dose:.2f} : model A ===", flush=True)
        mA, tkA = finetune(args.model, trA, args.mode, args.steps, lr, args.bs, ia)
        XA, lA = embed(mA, tkA, evA), lm_loss(mA, tkA, evA)
        del mA
        torch.cuda.empty_cache()
        print(f"=== {tag} dose {dose:.2f} : model B ===", flush=True)
        mB, tkB = finetune(args.model, trB, args.mode, args.steps, lr, args.bs, ib)
        XB, lB = embed(mB, tkB, evB), lm_loss(mB, tkB, evB)
        del mB
        torch.cuda.empty_cache()

        row = {"dose": dose, "shared": args.shared, "rep": args.rep,
               "input_sim": word_similarity(evA, evB),
               "loss_a": lA, "loss_b": lB,
               "knn": M.mutual_knn(XA, XB, args.k),
               "procr": M.procrustes_r2(XA, XB),
               "cka": M.cka(XA, XB),
               "shuffled": M.shuffled_null(XA, XB, k=args.k, reps=3)[0]}
        res["rows"].append(row)
        print(f"  -> input {row['input_sim']:.4f}  knn {row['knn']:.4f}  "
              f"procr {row['procr']:>6.3f}  loss {lA:.3f}/{lB:.3f}", flush=True)
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2)

    print(f"\n{'dose':>6}{'input-sim':>12}{'kNN':>10}{'Procrustes':>13}{'loss A/B':>16}")
    for r in res["rows"]:
        ab = f"{r['loss_a']:.2f}/{r['loss_b']:.2f}"
        print(f"{r['dose']:>6.2f}{r['input_sim']:>12.4f}{r['knn']:>10.4f}"
              f"{r['procr']:>13.3f}{ab:>16}")
    ic = [r["input_sim"] for r in res["rows"]]
    kn = [r["knn"] for r in res["rows"]]
    pr = [r["procr"] for r in res["rows"]]
    print(f"\nr(input, kNN)        = {np.corrcoef(ic, kn)[0,1]:+.3f}")
    print(f"r(input, Procrustes) = {np.corrcoef(ic, pr)[0,1]:+.3f}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

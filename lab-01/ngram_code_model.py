#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
N-gram model for code token prediction (Lab-01, AI4SE 2025)

Features
- Input: CSV/JSONL of code with either a `code_tokens` column (space/comma separated)
         or raw `original_code`/`code` column (we'll tokenize).
- Preprocessing: strip comments, skip import lines, normalize whitespace.
- Tokens: generic programming tokenizer for Java-like languages (works for others too).
- N-gram training: add-k smoothing (Laplace) or light absolute discounting.
- Evaluation: perplexity on eval set; picks best-N.
- Sampling: test contexts -> top-k next-token probabilities + one sampled completion.
- Output: metrics.json, and predictions.{jsonl|csv}.
"""

import argparse
import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

# -----------------------------
# Tokenization & preprocessing
# -----------------------------

COMMENT_BLOCK_RE = re.compile(r"/\*.*?\*/", flags=re.DOTALL)
COMMENT_LINE_RE  = re.compile(r"//.*?$", flags=re.MULTILINE)
WHITESPACE_RE    = re.compile(r"\s+")
IMPORT_RE        = re.compile(r"^\s*import\s+.+;", flags=re.MULTILINE)

# Java-like tokenizer (works reasonably for many C/Java-style languages)
TOKEN_RE = re.compile(
    r"""
    [A-Za-z_][A-Za-z_0-9]*        # identifiers / keywords
    | \d+\.\d+                    # floats
    | \d+                         # ints
    | ==|!=|<=|>=|&&|\|\|         # multi-char ops
    | [{}()[\].,;:+\-*/%&|^!<>?=] # single-char ops & punct
    | "[^"\\]*(?:\\.[^"\\]*)*"    # string literal
    | '[^'\\]*(?:\\.[^'\\]*)*'    # char literal
    """,
    re.VERBOSE | re.DOTALL,
)

def strip_comments_and_imports(code: str) -> str:
    code = COMMENT_BLOCK_RE.sub(" ", code)
    code = COMMENT_LINE_RE.sub(" ", code)
    code = IMPORT_RE.sub(" ", code)
    code = WHITESPACE_RE.sub(" ", code).strip()
    return code

def tokenize_code(code: str) -> List[str]:
    return [m.group(0) for m in TOKEN_RE.finditer(code)]

def parse_tokens_field(s: str) -> List[str]:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return []
    s = str(s).strip()
    if not s:
        return []
    if "," in s and " " not in s:
        return [t.strip() for t in s.split(",") if t.strip()]
    return [t for t in s.split() if t]


# -----------------------------
# N-gram model
# -----------------------------

BOS = "<BOS>"
EOS = "<EOS>"

@dataclass
class NGramConfig:
    n: int = 5
    smoothing: str = "addk"  # "addk" or "discount"
    k: float = 0.1           # Laplace k
    discount: float = 0.75   # for simple absolute discounting
    vocab_cutoff: int = 1    # min frequency to keep token

class NGramLM:
    def __init__(self, cfg: NGramConfig):
        self.cfg = cfg
        self.ngram_counts: Dict[Tuple[str, ...], int] = Counter()
        self.context_counts: Dict[Tuple[str, ...], int] = Counter()
        self.unigram_counts: Dict[str, int] = Counter()
        self.vocab: List[str] = []
        self.vocab_set: set = set()
        self._trained = False

    def _ngrams(self, sent: Sequence[str]) -> Iterable[Tuple[Tuple[str, ...], Tuple[str, ...]]]:
        n = self.cfg.n
        if len(sent) < n:
            return
        for i in range(n - 1, len(sent)):
            context = tuple(sent[i - (n - 1): i])
            full    = tuple(sent[i - (n - 1): i + 1])
            yield context, full

    def train(self, sequences: List[List[str]]):
        # vocab
        for seq in sequences:
            self.unigram_counts.update(seq)
        # cutoff
        self.vocab = [t for t, c in self.unigram_counts.items() if c >= self.cfg.vocab_cutoff]
        if BOS not in self.vocab: self.vocab.append(BOS)
        if EOS not in self.vocab: self.vocab.append(EOS)
        self.vocab_set = set(self.vocab)

        # ngram/context counts
        for seq in sequences:
            for context, full in self._ngrams(seq):
                self.ngram_counts[full]    += 1
                self.context_counts[context] += 1
        self._trained = True

    # ---------- fast single-token probability (no full distribution) ----------
    def _addk_prob_one(self, context: Tuple[str, ...], tok: str) -> float:
        k = self.cfg.k
        V = len(self.vocab)
        base = self.context_counts.get(context, 0)
        c    = self.ngram_counts.get(context + (tok,), 0)
        return (c + k) / (base + k * V)

    def _discount_prob_one(self, context: Tuple[str, ...], tok: str) -> float:
        # Light absolute discounting backoff (not full Kneser-Ney).
        D    = self.cfg.discount
        base = self.context_counts.get(context, 0)
        if base == 0:
            total = sum(self.unigram_counts.values())
            return self.unigram_counts.get(tok, 0) / max(total, 1)
        c = self.ngram_counts.get(context + (tok,), 0)
        if c > 0:
            return max(c - D, 0) / base
        # backoff mass -> distribute by unigram
        total_uni = sum(self.unigram_counts.values())
        if total_uni == 0:
            return 1.0 / max(len(self.vocab), 1)
        return self.unigram_counts.get(tok, 0) / total_uni
    # -------------------------------------------------------------------------

    def next_token_dist(self, context_tokens: Sequence[str]) -> Dict[str, float]:
        """Full distribution (needed for top-k / sampling)."""
        if not self._trained:
            raise RuntimeError("Model not trained.")
        n = self.cfg.n
        ctx = tuple(context_tokens[-(n-1):]) if n > 1 else tuple()
        V = len(self.vocab)
        probs: Dict[str, float] = {}
        if self.cfg.smoothing == "discount":
            # naive per-token loop (OK for small top-k)
            base = self.context_counts.get(ctx, 0)
            mass = 0.0
            for tok in self.vocab:
                c = self.ngram_counts.get(ctx + (tok,), 0)
                p = max(c - self.cfg.discount, 0) / base if base > 0 and c > 0 else 0.0
                if p > 0:
                    probs[tok] = p
                    mass += p
            leftover = max(1.0 - mass, 0.0)
            total_uni = sum(self.unigram_counts.values())
            if total_uni > 0:
                for tok in self.vocab:
                    probs[tok] = probs.get(tok, 0.0) + leftover * (self.unigram_counts[tok] / total_uni)
            else:
                add = leftover / V if V > 0 else 0.0
                for tok in self.vocab:
                    probs[tok] = probs.get(tok, 0.0) + add
        else:
            k = self.cfg.k
            base = self.context_counts.get(ctx, 0)
            denom = base + k * V
            for tok in self.vocab:
                c = self.ngram_counts.get(ctx + (tok,), 0)
                probs[tok] = (c + k) / max(denom, 1e-12)
        return probs

    def log_prob(self, sequence: Sequence[str]) -> float:
        n = self.cfg.n
        if len(sequence) < n:
            return float("-inf")
        lp = 0.0
        use_discount = (self.cfg.smoothing == "discount")
        for i in range(n - 1, len(sequence)):
            context = tuple(sequence[i - (n - 1): i])
            tok     = sequence[i]
            if use_discount:
                p = self._discount_prob_one(context, tok)
            else:
                p = self._addk_prob_one(context, tok)
            lp += math.log(max(p, 1e-12))
        return lp

    def perplexity(self, sequences: List[List[str]]) -> float:
        tok_count = 0
        lp_sum    = 0.0
        for seq in tqdm(sequences, desc=f"Perplexity(N={self.cfg.n})"):
            if len(seq) < self.cfg.n:
                continue
            tok_count += (len(seq) - (self.cfg.n - 1))
            n = self.cfg.n
            for i in range(n - 1, len(seq)):
                context = tuple(seq[i - (n - 1): i])
                tok     = seq[i]
                # single-point prob
                p = (self._discount_prob_one(context, tok)
                     if self.cfg.smoothing == "discount"
                     else self._addk_prob_one(context, tok))
                lp_sum += math.log(max(p, 1e-12))
        if tok_count == 0:
            return float("inf")
        avg_lp = lp_sum / tok_count
        return float(math.exp(-avg_lp))

    def topk(self, context_tokens: Sequence[str], k: int = 5) -> List[Tuple[str, float]]:
        dist = self.next_token_dist(context_tokens)
        return sorted(dist.items(), key=lambda x: x[1], reverse=True)[:k]

    def sample(self, context_tokens: Sequence[str], max_len: int = 50) -> List[str]:
        """Sample tokens until EOS / '}' / max_len."""
        out = []
        ctx = list(context_tokens)
        for _ in range(max_len):
            dist  = self.next_token_dist(ctx)
            toks  = np.array(list(dist.keys()))
            probs = np.array(list(dist.values()), dtype=np.float64)
            probs = probs / probs.sum() if probs.sum() > 0 else np.ones_like(probs) / len(probs)
            nxt   = np.random.choice(toks, p=probs)
            out.append(nxt)
            ctx.append(nxt)
            if nxt == EOS or nxt == "}":
                break
        return out


# -----------------------------
# Data loading
# -----------------------------

def load_corpus(path: str, min_loc: int, max_loc: int) -> Dict[str, List[List[str]]]:
    """
    Returns dict with 'train' and 'eval' => list of token sequences (with BOS/EOS).
    Accepts:
      - CSV/JSONL with code_tokens column
      - CSV/JSONL with original_code/code column (we tokenize)
      - If dataset_split exists, we still do a robust random split after filtering
        (to avoid row-index mismatch after filtering). For strict split, ask me to enable.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)

    if p.suffix.lower() == ".jsonl":
        rows = [json.loads(l) for l in open(p, "r", encoding="utf-8")]
        df = pd.DataFrame(rows)
    else:
        df = pd.read_csv(p, low_memory=False)

    code_tokens_col = next((c for c in ["code_tokens", "tokens", "tok"] if c in df.columns), None)
    raw_code_col    = next((c for c in ["original_code", "code", "source"] if c in df.columns), None)
    if code_tokens_col is None and raw_code_col is None:
        raise ValueError("No code column found. Expected one of: code_tokens / original_code / code")

    sequences: List[List[str]] = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Preparing corpus"):
        if code_tokens_col:
            toks = parse_tokens_field(row[code_tokens_col])
        else:
            raw   = str(row[raw_code_col])
            clean = strip_comments_and_imports(raw)
            toks  = tokenize_code(clean)

        # 用 token 数近似 LOC，给个宽松范围（可按需调整）
        # 约 ~3..100 LOC ≈ ~10..800 tokens
        if not (10 <= len(toks) <= 800):
            continue

        seq = [BOS, BOS] + toks + [EOS]
        sequences.append(seq)

    # 随机 80/20（稳妥）：若需严格使用 dataset_split，再改成按行过滤保持对齐
    random.shuffle(sequences)
    cut = int(0.8 * len(sequences))
    train, eval_ = sequences[:cut], sequences[cut:]
    return {"train": train, "eval": eval_}


# -----------------------------
# Training / evaluation / sampling
# -----------------------------

def train_and_select(corpus, ns, smoothing, addk, discount, vocab_cutoff):
    metrics = {}
    best_model = None
    best_pp = float("inf")

    for n in ns:
        print(f"[TRAIN] Start training N={n} ...", flush=True)
        cfg = NGramConfig(n=n, smoothing=smoothing, k=addk, discount=discount, vocab_cutoff=vocab_cutoff)
        model = NGramLM(cfg)
        model.train(corpus["train"])
        print(f"[EVAL] Computing perplexity for N={n} ...", flush=True)
        pp = model.perplexity(corpus["eval"])
        print(f"[DONE] N={n}, perplexity={pp:.4f}", flush=True)

        metrics[n] = {"perplexity": float(pp),
                      "train_size": len(corpus["train"]),
                      "eval_size": len(corpus["eval"])}
        if pp < best_pp:
            best_pp = pp
            best_model = model

    return best_model, metrics


def pick_eval_contexts(eval_seqs: List[List[str]], num: int, n: int) -> List[List[str]]:
    rng = random.Random(42)
    out = []
    tries = 0
    while len(out) < num and tries < num * 10:
        seq = rng.choice(eval_seqs)
        if len(seq) <= n:
            tries += 1
            continue
        i = rng.randint(n-1, len(seq)-2)  # pivot
        context = seq[:i]
        out.append(context)
        tries += 1
    return out

def sample_predictions(model: NGramLM,
                       contexts: List[List[str]],
                       topk: int = 5,
                       max_len: int = 50) -> List[Dict]:
    samples = []
    for ctx in tqdm(contexts, desc="Sampling"):
        visible    = ctx[-(model.cfg.n - 1):] if model.cfg.n > 1 else []
        preds      = model.topk(ctx, k=topk)
        completion = model.sample(ctx, max_len=max_len)
        samples.append({
            "context": " ".join(visible),
            "topk": [{"token": t, "prob": float(p)} for t, p in preds],
            "sampled": " ".join(completion)
        })
    return samples


# -----------------------------
# CLI
# -----------------------------

def main():
    ap = argparse.ArgumentParser(description="N-gram code language model (AI4SE Lab-01)")
    ap.add_argument("--corpus", required=True, help="Path to CSV/JSONL with code_tokens or original_code/code")
    ap.add_argument("--ns", type=str, default="3,5,7,11", help="Comma-separated N values to try, e.g., 3,5,7,11")
    ap.add_argument("--smoothing", choices=["addk", "discount"], default="addk")
    ap.add_argument("--addk", type=float, default=0.1, help="k for add-k smoothing")
    ap.add_argument("--discount", type=float, default=0.75, help="discount D for absolute discounting")
    ap.add_argument("--vocab_cutoff", type=int, default=1, help="Min frequency to keep a token")
    ap.add_argument("--num_samples", type=int, default=1000, help="Number of test contexts to sample")
    ap.add_argument("--topk", type=int, default=5, help="Top-k predictions to save")
    ap.add_argument("--max_len", type=int, default=50, help="Max length for a sampled completion")
    ap.add_argument("--out_dir", required=True, help="Output directory for metrics and predictions")
    ap.add_argument("--pred_format", choices=["jsonl", "csv"], default="jsonl")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load & preprocess corpus
    corpus = load_corpus(args.corpus, min_loc=3, max_loc=100)

    # Train & select best N by perplexity
    ns = [int(x) for x in args.ns.split(",") if x.strip()]
    model, metrics = train_and_select(
        corpus,
        ns=ns,
        smoothing=args.smoothing,
        addk=args.addk,
        discount=args.discount,
        vocab_cutoff=args.vocab_cutoff,
    )

    best_n = model.cfg.n
    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({"ns": ns, "chosen_n": best_n, "metrics": metrics}, f, indent=2)
    print(f"[OK] metrics -> {metrics_path}")
    print(f"[BEST] N={best_n}  perplexity={metrics[best_n]['perplexity']:.4f}")

    # Build contexts & sample
    contexts = pick_eval_contexts(corpus["eval"], num=args.num_samples, n=best_n)
    results  = sample_predictions(model, contexts, topk=args.topk, max_len=args.max_len)

    # Save predictions
    pred_base = out_dir / f"predictions_n{best_n}.{args.pred_format}"
    if args.pred_format == "jsonl":
        with open(pred_base, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    else:
        rows = []
        for r in results:
            rows.append({
                "context": r["context"],
                "topk": json.dumps(r["topk"], ensure_ascii=False),
                "sampled": r["sampled"]
            })
        pd.DataFrame(rows).to_csv(pred_base, index=False)
    print(f"[OK] predictions -> {pred_base}")

if __name__ == "__main__":
    main()

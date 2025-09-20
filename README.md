# ai4sw-lab
---

## Lab-00: Mining Java Methods  

- Extract Java methods from GitHub repositories listed in `repos.txt`.  
- Dataset builder parses Java source code, extracts method signatures, bodies, and metadata.  
- Output is stored as a **CSV dataset** at `dataset/java_methods.csv`.  

### Sources
I collected Java methods from several open-source GitHub repositories, including guava, commons-io, gson, jackson-databind, and okhttp. These were cloned automatically using a Python script that caches repositories locally to avoid repeated downloads.

### Extraction
I used the javalang parser to identify method declarations and extract their code spans. For each method, I recorded metadata such as repository name, commit SHA, file path, start/end lines, method signature, and code tokens (produced by a simple Java-style tokenizer). Javadoc comments were also preserved when available.

### Cleaning

Removed methods shorter than 3 lines of code.

Removed overly long methods (>100 lines).

Skipped abstract/interface methods without bodies.

Ignored invalid Java files or parsing errors.

Normalized whitespace, replaced tabs with spaces, and ensured newlines were stored consistently (\n).

Deduplicated methods by computing a SHA-256 hash of normalized code.

### Statistics

Total methods extracted: ~25,000.

After cleaning/deduplication: 22,913.

Train split: 20,000 methods.

Eval split: 2,913 methods.

Average method length: ~18 lines (min: 3, max: 100).

Average tokens per method: ~120.

## Lab-01: N-gram Language Model for Code Completion

This lab trains a simple **N-gram model** on the Java methods dataset from Lab-00, and evaluates it by perplexity. It also samples predictions for ≥1000 contexts.

### How to Run

```bash
python ngram_code_model.py \
  --corpus ../lab-00/java_methods_ds/java_methods.csv \
  --ns 3,5,7,11 \
  --smoothing addk \
  --addk 0.1 \
  --num_samples 1000 \
  --topk 5 \
  --out_dir ./lab01_outputs \
  --pred_format jsonl
```

Outputs

metrics.json → perplexity of different N, best N selected
predictions_n{bestN}.jsonl → list of samples with:
- context (prefix tokens)
- top-k predictions with probabilities
- sampled completion

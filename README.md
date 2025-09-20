# ai4sw-lab
## 📂 Repository Structure  
ai4sw-lab/
│── lab-00/ # Lab-00: Mining Java Methods
│ ├── build_java_methods_dataset.py
│ ├── repos.txt
│ ├── dataset/
│ │ └── java_methods.csv
│
│── lab-01/ # Lab-01: N-gram Language Model
│ ├── ngram_code_model.py
│ ├── lab01_outputs/
│ │ ├── metrics.json
│ │ └── predictions_n3.jsonl
│
│── README.md


---

## 🔹 Lab-00: Mining Java Methods  

- Extract Java methods from GitHub repositories listed in `repos.txt`.  
- Dataset builder parses Java source code, extracts method signatures, bodies, and metadata.  
- Output is stored as a **CSV dataset** at `dataset/java_methods.csv`.  

### Run  
```bash
python build_java_methods_dataset.py \
  --repos_file repos.txt \
  --out_dir dataset \
  --target_train 20000 \
  --target_eval 5000

Lab-01: N-gram Language Model

Implements a probabilistic N-gram model for code completion.

Supports:

Add-k smoothing (Laplace)

Absolute discounting (KN-lite)

Evaluates using perplexity on an eval split.

Generates predictions on 1000+ random contexts from the test set.
python ngram_code_model.py \
  --corpus lab-00/dataset/java_methods.csv \
  --ns 3,5,7,11 \
  --smoothing addk \
  --addk 0.1 \
  --num_samples 1000 \
  --topk 5 \
  --out_dir lab-01/lab01_outputs \
  --pred_format jsonl
📊 Example Output

metrics.json

{
  "ns": [3, 5, 7, 11],
  "chosen_n": 3,
  "metrics": {
    "3": {"perplexity": 239.43, "train_size": 35600, "eval_size": 8907}
  }
}


predictions_n3.jsonl (sample)

{
  "context": "for ( int",
  "topk": [
    {"token": "i", "prob": 0.62},
    {"token": "j", "prob": 0.21},
    {"token": "k", "prob": 0.09}
  ],
  "sampled": "i = 0 ; i < n ; i ++ ) { }"
}

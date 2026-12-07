# DATA304 Final Project: Matching Reviews to Products

Given 5 reviews of an unknown product, rank the 10 most likely products from a 50,000-item catalog.
Final Kaggle public Recall@10: **0.71265**.

## Pipeline
1. **BM25** over product metadata (title x4 + store + features + description), k1=4.0, b=1.0.
2. **Dense retriever**: `bert-base-uncased` fine-tuned with InfoNCE (in-batch + BM25 hard negatives).
3. **RRF fusion** of BM25 and dense top-100 lists.
4. **Cross-encoder** (`bert-base-uncased`) fine-tuned with a listwise softmax loss; rescores the fused top-100.
5. **LightGBM LambdaRank** combines BM25, dense, RRF, cross-encoder and lexical features -> top-10.

Only `bert-base-uncased` (pretrained on BookCorpus + Wikipedia) is used; no model trained on Amazon data.
No external LLM API was used.

## Setup
```
pip install -r requirements.txt
mkdir data   # put catalog.json, train_gold.json, test_queries.json, category_taxonomy.txt here
```

## Reproduce

### Exact reproduction with our trained models (recommended)
GPU training is not bit-for-bit deterministic: retraining from scratch gives about ±1–2 points
of Recall@10 (our fresh-clone retraining run got dev 0.6925 vs 0.7085).
To reproduce the submitted score, use our trained models:
```
pip install gdown
mkdir -p outputs
gdown 1nDrvY2QzovHIbhsbROGdpDi-tCIm4Zo9 -O outputs/models.zip
cd outputs && unzip models.zip && cd ..
bash run.sh <student_id>
```
This creates `outputs/dense_ft/` and `outputs/ce/`; `run.sh` then skips both training steps.
Manual download link: https://drive.google.com/file/d/1nDrvY2QzovHIbhsbROGdpDi-tCIm4Zo9/view?usp=sharing

### Full retraining from scratch
```
bash run.sh <student_id>
```
Output: `outputs/<student_id>_final.csv`. Runtime: about 4 hours on one NVIDIA L4 (24 GB)
(about 3 hours when the trained models are downloaded).
Seeds are fixed (Python, NumPy, PyTorch, LightGBM).

## Results (Recall@10)
| Method | Dev (2,000 held-out train queries) | Kaggle public |
|---|---|---|
| BM25 (tuned) | 0.4790 | 0.4996 |
| Dense, fine-tuned | 0.4910 | 0.4968 |
| RRF fusion | 0.6140 | 0.6328 |
| LightGBM LTR | 0.6570 | 0.6742 |
| LTR + cross-encoder (top-50) | 0.7010 | 0.7082 |
| **LTR + cross-encoder (top-100)** | **0.7085** | **0.7127** |

## Files
| File | Purpose |
|---|---|
| `src/utils.py` | Data loading, seeds, dev split, Recall@k, submission writer |
| `src/bm25.py` | BM25 retrieval |
| `src/dense.py` | Dense retrieval (embedding + search) |
| `src/train_dense.py` | Dense retriever fine-tuning |
| `src/fusion.py` | Reciprocal Rank Fusion |
| `src/train_ce.py` | Cross-encoder training |
| `src/score_ce.py` | Cross-encoder scoring of candidates |
| `src/ltr.py` | LightGBM LambdaRank reranker |
| `run.sh` | Runs the full pipeline |
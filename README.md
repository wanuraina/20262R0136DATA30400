# DATA304 Final Project: Matching Reviews to Products

Given 5 reviews of an unknown product, rank the 10 most likely products from a 50,000-item catalog.
Final submission (LTR + ensemble of two cross-encoders): Kaggle public Recall@10 **0.71638**.

## Pipeline
1. **BM25** over product metadata (title x4 + store + features + description), k1=4.0, b=1.0.
2. **Dense retriever**: `bert-base-uncased` fine-tuned with InfoNCE (in-batch + BM25 hard negatives).
3. **RRF fusion** of BM25 and dense top-100 lists.
4. **Two cross-encoders** (CE1, CE2; `bert-base-uncased`) fine-tuned with a listwise softmax loss; each rescores the fused top-100.
5. **LightGBM LambdaRank** combines BM25, dense, RRF, averaged cross-encoder and lexical features -> top-10.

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
of Recall@10. To reproduce the submitted scores, use our trained models
(`dense_ft`, `ce` = CE1, `ce2` = CE2):
```
pip install gdown
mkdir -p outputs
gdown 1nDrvY2QzovHIbhsbROGdpDi-tCIm4Zo9 -O outputs/models.zip
cd outputs && unzip models.zip && cd ..
bash run.sh <student_id>
```
`run.sh` then skips all training steps. Manual download link:
https://drive.google.com/file/d/1nDrvY2QzovHIbhsbROGdpDi-tCIm4Zo9/view?usp=sharing

Outputs:
- `outputs/<student_id>_final.csv`: final submission, LTR + CE1+CE2 ensemble (public 0.71638)
- `outputs/<student_id>_ce2_final.csv`: LTR + CE2 only (public 0.71658)

Runtime: about 6 hours on one NVIDIA L4 (24 GB), mostly cross-encoder scoring of the test set.

### Full retraining from scratch
```
bash run.sh <student_id>
```
Without the downloaded models, `run.sh` also trains the dense retriever and both cross-encoders
(about 1.5 hours more). Seeds are fixed (Python, NumPy, PyTorch, LightGBM).

## Results (Recall@10)
| Method | Dev (2,000 held-out train queries) | Kaggle public |
|---|---|---|
| BM25 (tuned) | 0.4790 | 0.4996 |
| Dense, fine-tuned | 0.4910 | 0.4968 |
| RRF fusion | 0.6140 | 0.6328 |
| LightGBM LTR | 0.6570 | 0.6742 |
| LTR + CE1 (top-100) | 0.7085 | 0.7127 |
| LTR + CE2 (top-100) | 0.6995 | 0.7166 |
| **LTR + CE1+CE2 ensemble (final)** | **0.7015** | **0.7164** |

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
| `src/ltr.py` | LightGBM LambdaRank reranker (supports cross-encoder ensembles and feature ablations) |
| `src/ce_only.py` | Ablation: ranking by the cross-encoder alone |
| `src/case_study.py` | Finds success/failure examples on the dev set for the report |
| `run.sh` | Runs the full pipeline |
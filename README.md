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
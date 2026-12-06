set -e
ID=${1:-studentID}
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
mkdir -p outputs

echo "[1/6] BM25 retrieval"
python src/bm25.py --title_weight 4 --k1 4.0 --b 1.0 --submit --student_id "$ID"

echo "[2/6] Fine-tune dense retriever (in-batch + BM25 hard negatives)"
python src/train_dense.py --out outputs/dense_ft
rm -f outputs/cat_emb_outputs_dense_ft_*          # never reuse stale catalog embeddings

echo "[3/6] Dense retrieval candidates"
python src/dense.py --model outputs/dense_ft --q_prefix "" --p_prefix "" --max_len 384 \
                    --mode concat --submit --student_id "$ID"

echo "[4/6] Train cross-encoder reranker (listwise softmax loss)"
python src/train_ce.py --out outputs/ce

echo "[5/6] Score top-100 fused candidates with the cross-encoder"
rm -f outputs/ce_scores_top100.pkl
python src/score_ce.py --split dev  --top 100 --out ce_scores_top100.pkl
python src/score_ce.py --split test --top 100 --out ce_scores_top100.pkl

echo "[6/6] LightGBM LambdaRank on all features -> final submission"
python src/ltr.py --rounds 300 --leaves 7 --lr 0.03 --ce_file ce_scores_top100.pkl \
                  --submit --student_id "$ID"

echo "Done: outputs/${ID}_final.csv"
import argparse, pickle
from utils import load_all, split_train, recall_at_k, write_submission, OUT_DIR


def rrf(lists, weights, k):
    scores = {}
    for ranked, w in zip(lists, weights):
        for rank, item in enumerate(ranked):
            scores[item] = scores.get(item, 0) + w / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense_file", default="dense_candidates_outputs_dense_ft_384.pkl")
    ap.add_argument("--w_dense", type=float, default=1.0)   
    ap.add_argument("--k", type=int, default=60)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--student_id", default="studentID")
    args = ap.parse_args()

    catalog, train, test = load_all()
    _, dev = split_train(train)
    bm = pickle.load(open(OUT_DIR / "bm25_candidates.pkl", "rb"))
    de = pickle.load(open(OUT_DIR / args.dense_file, "rb"))

    def fuse(split, instances):
        return [rrf([bm[split][x["query_id"]][0], de[split][x["query_id"]][0]],
                    [1.0, args.w_dense], args.k) for x in instances]

    dev_ranked = fuse("dev", dev)
    gold = [x["item_id"] for x in dev]
    print(f"w_dense={args.w_dense} k={args.k}  "
          f"R@10={recall_at_k(dev_ranked, gold, 10):.4f}  R@100={recall_at_k(dev_ranked, gold, 100):.4f}")

    if args.submit:
        write_submission([x["query_id"] for x in test], fuse("test", test),
                         OUT_DIR / f"{args.student_id}_final.csv", [it["item_id"] for it in catalog])


if __name__ == "__main__":
    main()
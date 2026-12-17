import argparse, pickle
from utils import load_all, split_train, recall_at_k, write_submission, OUT_DIR
from fusion import rrf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ce_file", default="ce_scores_top100.pkl")
    ap.add_argument("--dense_file", default="dense_candidates_outputs_dense_ft_384.pkl")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--student_id", default="studentID")
    args = ap.parse_args()

    catalog, train, test = load_all()
    _, dev = split_train(train)
    bm = pickle.load(open(OUT_DIR / "bm25_candidates.pkl", "rb"))
    de = pickle.load(open(OUT_DIR / args.dense_file, "rb"))
    ce = pickle.load(open(OUT_DIR / args.ce_file, "rb"))

    def ranked(split, data):
        out = []
        for x in data:
            qid = x["query_id"]
            fused = rrf([bm[split][qid][0], de[split][qid][0]], [1.0, 1.0], 30)
            sc = ce[split][qid]
            top = sorted(sc, key=sc.get, reverse=True)
            out.append(top + [c for c in fused if c not in sc])
        return out

    gold = [x["item_id"] for x in dev]
    print(f"[dev] cross-encoder only ({args.ce_file}) R@10 = {recall_at_k(ranked('dev', dev), gold, 10):.4f}")
    if args.submit:
        write_submission([x["query_id"] for x in test], ranked("test", test),
                         OUT_DIR / f"{args.student_id}_final.csv", [it["item_id"] for it in catalog])


if __name__ == "__main__":
    main()
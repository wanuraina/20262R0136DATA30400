import argparse, pickle
import bm25s
import Stemmer
from utils import set_seed, load_all, split_train, recall_at_k, write_submission, OUT_DIR


def product_text(item, title_weight):
    # Repeat the title so its words count more
    parts = [item["title"]] * title_weight
    for field in ["store", "features", "description"]:
        if item.get(field):
            parts.append(item[field])
    return " ".join(parts)


def query_text(instance):
    # Simplest approach: join all 5 reviews into one query
    return " ".join(r["text"] for r in instance["reviews"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--title_weight", type=int, default=2)
    ap.add_argument("--k1", type=float, default=1.2)
    ap.add_argument("--b", type=float, default=0.75)
    ap.add_argument("--no_stem", action="store_true")
    ap.add_argument("--submit", action="store_true")      # also run on test and write the CSV
    ap.add_argument("--student_id", default="studentID")
    args = ap.parse_args()

    set_seed(42)
    catalog, train, test = load_all()
    tr, dev = split_train(train)
    item_ids = [it["item_id"] for it in catalog]
    stemmer = None if args.no_stem else Stemmer.Stemmer("english")

    # 1) Index the catalog
    corpus = [product_text(it, args.title_weight) for it in catalog]
    corpus_tokens = bm25s.tokenize(corpus, stopwords="en", stemmer=stemmer)
    retriever = bm25s.BM25(k1=args.k1, b=args.b)
    retriever.index(corpus_tokens)

    # 2) Search: returns positions in the catalog, which we map back to item IDs
    def search(instances, k=100):
        q_tokens = bm25s.tokenize([query_text(x) for x in instances], stopwords="en", stemmer=stemmer)
        docs, scores = retriever.retrieve(q_tokens, k=k, n_threads=-1)
        return [[item_ids[d] for d in row] for row in docs], scores

    # 3) Evaluate on dev
    dev_ranked, _ = search(dev)
    gold = [x["item_id"] for x in dev]
    print(f"title_weight={args.title_weight} k1={args.k1} b={args.b} stem={not args.no_stem}")
    print(f"[dev] Recall@10  = {recall_at_k(dev_ranked, gold, 10):.4f}")
    print(f"[dev] Recall@100 = {recall_at_k(dev_ranked, gold, 100):.4f}")

    # 4) Final run: save top-100 candidates for later steps and write the Kaggle CSV
    if args.submit:
        OUT_DIR.mkdir(exist_ok=True)
        cands = {}
        for name, data in [("train", tr), ("dev", dev), ("test", test)]:
            ranked, scores = search(data)
            cands[name] = {x["query_id"]: (r, s.tolist()) for x, r, s in zip(data, ranked, scores)}
        with open(OUT_DIR / "bm25_candidates.pkl", "wb") as f:
            pickle.dump(cands, f)
        test_ranked = [cands["test"][x["query_id"]][0] for x in test]
        write_submission([x["query_id"] for x in test], test_ranked,
                         OUT_DIR / f"{args.student_id}_final.csv", item_ids)


if __name__ == "__main__":
    main()
"""Find success and failure examples on the dev set for the report's case study.

Writes outputs/case_study.txt. Read it yourself in JupyterLab: do NOT paste the reviews
(or summaries of them) into any AI tool, which the course rules forbid.

Usage: python src/case_study.py
"""
import pickle
from utils import load_all, split_train, OUT_DIR
from fusion import rrf

N_EACH = 8


def rank_of(item, ranked):
    return ranked.index(item) + 1 if item in ranked else None


def main():
    catalog, train, _ = load_all()
    _, dev = split_train(train)
    items = {it["item_id"]: it for it in catalog}
    bm = pickle.load(open(OUT_DIR / "bm25_candidates.pkl", "rb"))["dev"]
    de = pickle.load(open(OUT_DIR / "dense_candidates_outputs_dense_ft_384.pkl", "rb"))["dev"]
    ce = pickle.load(open(OUT_DIR / "ce_scores_top100.pkl", "rb"))["dev"]

    successes, failures = [], []
    for x in dev:
        qid, gold = x["query_id"], x["item_id"]
        b_list, d_list = bm[qid][0], de[qid][0]
        fused = rrf([b_list, d_list], [1.0, 1.0], 30)
        sc = ce[qid]
        ce_list = sorted(sc, key=sc.get, reverse=True)
        r = dict(bm25=rank_of(gold, b_list), dense=rank_of(gold, d_list),
                 fused=rank_of(gold, fused), ce=rank_of(gold, ce_list))
        entry = (x, r, ce_list[:3])
        # Success: cross-encoder ranks it 1st although BM25 did not have it in its top-10.
        if r["ce"] == 1 and (r["bm25"] is None or r["bm25"] > 10):
            successes.append(entry)
        # Failure: it was in the candidate pool, but the cross-encoder put it outside the top-10.
        elif r["fused"] is not None and r["fused"] <= 100 and (r["ce"] is None or r["ce"] > 10):
            failures.append(entry)

    def show(f, title, entries):
        f.write(f"{'=' * 100}\n{title}  ({len(entries)} found, showing {min(N_EACH, len(entries))})\n{'=' * 100}\n")
        for x, r, top3 in entries[:N_EACH]:
            f.write(f"\nQUERY {x['query_id']}   category: {x.get('category_path', '')}\n")
            f.write(f"Gold rank -> BM25: {r['bm25']}  dense: {r['dense']}  fused: {r['fused']}  cross-encoder: {r['ce']}\n")
            f.write(f"GOLD product : {items[x['item_id']]['title']}\n")
            for i, c in enumerate(top3, 1):
                mark = "  <- gold" if c == x["item_id"] else ""
                f.write(f"CE #{i}        : {items[c]['title']}{mark}\n")
            for j, rv in enumerate(x["reviews"], 1):
                f.write(f"  review {j} ({rv.get('rating')}*): {rv['text'][:400]}\n")
            f.write("-" * 100 + "\n")

    with open(OUT_DIR / "case_study.txt", "w", encoding="utf-8") as f:
        show(f, "SUCCESSES: cross-encoder #1, BM25 not in top-10", successes)
        show(f, "FAILURES: in candidate pool, cross-encoder rank > 10", failures)
    print(f"{len(successes)} successes, {len(failures)} failures -> {OUT_DIR / 'case_study.txt'}")


if __name__ == "__main__":
    main()

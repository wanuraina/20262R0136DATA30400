import argparse, pickle, re
import numpy as np
import lightgbm as lgb
from utils import set_seed, load_all, split_train, recall_at_k, write_submission, OUT_DIR

FEATURES = ["bm25_rank", "dense_rank", "bm25_score", "dense_score", "bm25_rel", "dense_gap",
            "rrf", "in_both", "title_overlap_frac", "title_overlap_cnt", "store_in_reviews",
            "title_len", "has_desc", "feat_len"]
CE_FEATURES = ["ce_score", "ce_gap", "ce_rank"]
WORD = re.compile(r"[a-z0-9]+")


def words(s):
    return set(WORD.findall(s.lower()))


def build_query(x, split, bm, de, items, with_label, ce=None):
    """Features for every candidate of one query (union of BM25 and dense top-100)."""
    qid = x["query_id"]
    b_ids, b_sc = bm[split][qid]
    d_ids, d_sc = de[split][qid]
    b_rank = {c: r for r, c in enumerate(b_ids)}
    d_rank = {c: r for r, c in enumerate(d_ids)}
    b_score, d_score = dict(zip(b_ids, b_sc)), dict(zip(d_ids, d_sc))
    reviews = " ".join(r["text"] for r in x["reviews"]).lower()
    rev_words = words(reviews)

    ce_q = ce[split][qid] if ce else None
    if ce_q:
        ce_sorted = sorted(ce_q, key=ce_q.get, reverse=True)
        ce_rank = {c: r for r, c in enumerate(ce_sorted)}
        ce_max, ce_min = ce_q[ce_sorted[0]], ce_q[ce_sorted[-1]]

    cands = list(dict.fromkeys(b_ids + d_ids))
    rows, labels = [], []
    for c in cands:
        it = items[c]
        title_words = words(it["title"])
        overlap = len(title_words & rev_words)
        store = (it.get("store") or "").lower().strip()
        br, dr = b_rank.get(c, 100), d_rank.get(c, 100)          # 100 = "not in that list"
        bs, ds = b_score.get(c, b_sc[-1]), d_score.get(c, d_sc[-1])
        row = [br, dr, bs, ds,
               bs / (b_sc[0] + 1e-9),                             # relative to the query's best BM25
               ds - d_sc[0],                                      # gap to the query's best dense
               1 / (31 + br) + 1 / (31 + dr),                     # the RRF score itself
               int(c in b_rank and c in d_rank),
               overlap / (len(title_words) + 1e-9), overlap,
               int(len(store) > 2 and store in reviews),
               len(title_words), int(bool(it.get("description"))),
               len((it.get("features") or "").split())]
        if ce_q:
            s = ce_q.get(c, ce_min - 1.0)                         # not scored = below the worst scored
            row += [s, s - ce_max, ce_rank.get(c, 50)]
        rows.append(row)
        if with_label:
            labels.append(int(c == x["item_id"]))
    return np.array(rows, dtype=np.float32), np.array(labels), cands


def stack(per_query):
    X = np.vstack([q[0] for q in per_query])
    y = np.concatenate([q[1] for q in per_query])
    groups = [len(q[2]) for q in per_query]
    return X, y, groups


def rank(model, per_query):
    out = []
    for X, _, cands in per_query:
        p = model.predict(X)
        out.append([cands[j] for j in np.argsort(-p)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense_file", default="dense_candidates_outputs_dense_ft_384.pkl")
    ap.add_argument("--ce_file", default=None)
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--student_id", default="studentID")
    args = ap.parse_args()

    set_seed(42)
    catalog, train, test = load_all()
    _, dev = split_train(train)
    items = {it["item_id"]: it for it in catalog}
    bm = pickle.load(open(OUT_DIR / "bm25_candidates.pkl", "rb"))
    de = pickle.load(open(OUT_DIR / args.dense_file, "rb"))
    ce = pickle.load(open(OUT_DIR / args.ce_file, "rb")) if args.ce_file else None

    params = dict(objective="lambdarank", metric="ndcg", eval_at=[10],
                  learning_rate=args.lr, num_leaves=args.leaves, min_data_in_leaf=50,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  seed=42, deterministic=True, num_threads=4, verbose=-1)

    dev_q = [build_query(x, "dev", bm, de, items, True, ce) for x in dev]
    gold = [x["item_id"] for x in dev]

    # 5-fold cross-validation on dev
    idx = np.random.RandomState(42).permutation(len(dev))
    ranked = [None] * len(dev)
    for fold in np.array_split(idx, 5):
        tr_idx = np.setdiff1d(idx, fold)
        X, y, g = stack([dev_q[i] for i in tr_idx])
        model = lgb.train(params, lgb.Dataset(X, y, group=g), num_boost_round=args.rounds)
        for i, r in zip(fold, rank(model, [dev_q[i] for i in fold])):
            ranked[i] = r
    print(f"rounds={args.rounds} lr={args.lr} leaves={args.leaves} ce={args.ce_file}")
    print(f"[dev, 5-fold CV] Recall@10 = {recall_at_k(ranked, gold, 10):.4f}")

    # Train on all of dev, show which features matter
    X, y, g = stack(dev_q)
    model = lgb.train(params, lgb.Dataset(X, y, group=g), num_boost_round=args.rounds)
    imp = model.feature_importance("gain")
    names = FEATURES + (CE_FEATURES if ce else [])
    for name, v in sorted(zip(names, imp), key=lambda t: -t[1]):
        print(f"  {name:20s} {v / imp.sum():.3f}")

    if args.submit:
        test_q = [build_query(x, "test", bm, de, items, False, ce) for x in test]
        write_submission([x["query_id"] for x in test], rank(model, test_q),
                         OUT_DIR / f"{args.student_id}_final.csv", list(items))


if __name__ == "__main__":
    main()
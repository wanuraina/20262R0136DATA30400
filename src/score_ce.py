import argparse, pickle
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from utils import set_seed, load_all, split_train, recall_at_k, OUT_DIR
from dense import product_text
from fusion import rrf
from train_ce import query_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="outputs/ce")
    ap.add_argument("--dense_file", default="dense_candidates_outputs_dense_ft_384.pkl")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--out", default="ce_scores.pkl")
    args = ap.parse_args()

    set_seed(42)
    catalog, train, test = load_all()
    _, dev = split_train(train)
    data = dev if args.split == "dev" else test
    items = {it["item_id"]: it for it in catalog}
    bm = pickle.load(open(OUT_DIR / "bm25_candidates.pkl", "rb"))[args.split]
    de = pickle.load(open(OUT_DIR / args.dense_file, "rb"))[args.split]

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).cuda().eval()

    fused_lists, pairs = {}, []
    for x in data:
        qid = x["query_id"]
        fused = rrf([bm[qid][0], de[qid][0]], [1.0, 1.0], 30)
        fused_lists[qid] = fused
        q = query_text(x)
        for c in fused[:args.top]:
            pairs.append((qid, c, q, product_text(items[c])))

    scores = {}
    with torch.no_grad():
        for i in tqdm(range(0, len(pairs), args.bs)):
            chunk = pairs[i:i + args.bs]
            enc = tok([p[2] for p in chunk], [p[3] for p in chunk], truncation="longest_first",
                      max_length=args.max_len, padding=True, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = model(**enc).logits.squeeze(-1).float().cpu().tolist()
            for (qid, c, _, _), v in zip(chunk, s):
                scores.setdefault(qid, {})[c] = v

    path = OUT_DIR / args.out
    all_scores = pickle.load(open(path, "rb")) if path.exists() else {}
    all_scores[args.split] = scores
    pickle.dump(all_scores, open(path, "wb"))
    print("Saved scores to", path, flush=True)

    if args.split == "dev":
        gold = [x["item_id"] for x in dev]
        fused_ranked = [fused_lists[x["query_id"]] for x in dev]
        ce_ranked = []
        for x in dev:
            sc = scores[x["query_id"]]
            top = sorted(sc, key=sc.get, reverse=True)
            ce_ranked.append(top + [c for c in fused_lists[x["query_id"]] if c not in sc])
        print(f"[dev] fusion R@10            = {recall_at_k(fused_ranked, gold, 10):.4f}")
        print(f"[dev] cross-encoder R@10     = {recall_at_k(ce_ranked, gold, 10):.4f}")
        print(f"[dev] upper bound (R@{args.top}) = {recall_at_k(fused_ranked, gold, args.top):.4f}")


if __name__ == "__main__":
    main()
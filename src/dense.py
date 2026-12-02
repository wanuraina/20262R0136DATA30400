import argparse, pickle
import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from utils import set_seed, load_all, split_train, recall_at_k, write_submission, OUT_DIR

def product_text(item):
    parts = [item["title"]]
    for field in ["store", "features", "description"]:
        if item.get(field):
            parts.append(item[field])
    return " | ".join(parts)

def encode(model, texts, prefix, bs):
    return model.encode([prefix + t for t in texts], batch_size=bs, convert_to_tensor=True,
                        normalize_embeddings=True, show_progress_bar=True)

def embed_queries(model, instances, mode, prefix, bs):
    if mode == "concat":
        # (a) join the 5 reviews into one text, one vector
        texts = [" ".join(r["text"] for r in x["reviews"]) for x in instances]
        return encode(model, texts, prefix, bs)
    # (b) one vector per review, then average the 5 vectors
    flat = [r["text"] for x in instances for r in x["reviews"]]
    e = encode(model, flat, prefix, bs).view(len(instances), 5, -1).mean(dim=1)
    return F.normalize(e, dim=-1)

def search(q_emb, cat_emb, k=100, chunk=1024):
    all_idx, all_scores = [], []
    for i in range(0, len(q_emb), chunk):
        scores = q_emb[i:i + chunk] @ cat_emb.T
        v, idx = scores.topk(k, dim=1)
        all_idx.append(idx.cpu())
        all_scores.append(v.float().cpu())
    return torch.cat(all_idx).numpy(), torch.cat(all_scores).numpy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="intfloat/e5-base-v2")
    ap.add_argument("--q_prefix", default="query: ")       
    ap.add_argument("--p_prefix", default="passage: ")
    ap.add_argument("--mode", choices=["concat", "mean"], default="concat")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--student_id", default="studentID")
    args = ap.parse_args()

    set_seed(42)
    catalog, train, test = load_all()
    tr, dev = split_train(train)
    item_ids = [it["item_id"] for it in catalog]

    model = SentenceTransformer(args.model, device="cuda")
    model.max_seq_length = args.max_len
    model.half()                                       

    OUT_DIR.mkdir(exist_ok=True)
    tag = f"{args.model.replace('/', '_')}_{args.max_len}"
    cache = OUT_DIR / f"cat_emb_{tag}.pt"
    if cache.exists():
        cat_emb = torch.load(cache).cuda()
    else:
        cat_emb = encode(model, [product_text(it) for it in catalog], args.p_prefix, args.bs)
        torch.save(cat_emb.cpu(), cache)

    def run(instances):
        q = embed_queries(model, instances, args.mode, args.q_prefix, args.bs)
        idx, scores = search(q, cat_emb)
        return [[item_ids[j] for j in row] for row in idx], scores

    dev_ranked, _ = run(dev)
    gold = [x["item_id"] for x in dev]
    print(f"model={args.model} mode={args.mode} max_len={args.max_len}")
    print(f"[dev] Recall@10  = {recall_at_k(dev_ranked, gold, 10):.4f}")
    print(f"[dev] Recall@100 = {recall_at_k(dev_ranked, gold, 100):.4f}")

    if args.submit:
        cands = {}
        for name, data in [("train", tr), ("dev", dev), ("test", test)]:
            ranked, scores = run(data)
            cands[name] = {x["query_id"]: (r, s.tolist()) for x, r, s in zip(data, ranked, scores)}
        with open(OUT_DIR / f"dense_candidates_{tag}.pkl", "wb") as f:
            pickle.dump(cands, f)
        test_ranked = [cands["test"][x["query_id"]][0] for x in test]
        write_submission([x["query_id"] for x in test], test_ranked,
                         OUT_DIR / f"{args.student_id}_final.csv", item_ids)

if __name__ == "__main__":
    main()
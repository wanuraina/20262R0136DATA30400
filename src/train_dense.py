import argparse, math, pickle, random
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from utils import set_seed, load_all, split_train, OUT_DIR
from dense import product_text            


def query_text(x):
    return " ".join(r["text"] for r in x["reviews"])


def embed(model, tok, texts, max_len):
    batch = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to("cuda")
    out = model(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1).float()
    emb = (out * mask).sum(1) / mask.sum(1)            
    return F.normalize(emb, dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bert-base-uncased")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--tau", type=float, default=0.05)      
    ap.add_argument("--n_hard", type=int, default=1)        
    ap.add_argument("--hard_top", type=int, default=30)     
    ap.add_argument("--out", default="outputs/dense_ft")
    args = ap.parse_args()

    set_seed(42)
    catalog, train, _ = load_all()
    tr, _ = split_train(train)                               
    items = {it["item_id"]: it for it in catalog}
    bm25 = pickle.load(open(OUT_DIR / "bm25_candidates.pkl", "rb"))["train"]

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total = args.epochs * math.ceil(len(tr) / args.bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    rng = random.Random(42)

    model.train()
    for ep in range(args.epochs):
        order = list(range(len(tr)))
        rng.shuffle(order)
        for step, i in enumerate(range(0, len(order), args.bs)):
            batch = [tr[j] for j in order[i:i + args.bs]]
            queries = [query_text(x) for x in batch]
            docs = [product_text(items[x["item_id"]]) for x in batch]      
            for x in batch:                                                
                cands = [c for c in bm25[x["query_id"]][0][:args.hard_top] if c != x["item_id"]]
                docs += [product_text(items[c]) for c in rng.sample(cands, args.n_hard)]

            with torch.autocast("cuda", dtype=torch.bfloat16):
                q = embed(model, tok, queries, args.max_len)
                d = embed(model, tok, docs, args.max_len)
            scores = (q.float() @ d.float().T) / args.tau                  
            labels = torch.arange(len(batch), device="cuda")              
            loss = F.cross_entropy(scores, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            if step % 50 == 0:
                print(f"epoch {ep + 1} step {step}/{math.ceil(len(tr) / args.bs)} loss {loss.item():.4f}")

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print("Saved model to", args.out)


if __name__ == "__main__":
    main()
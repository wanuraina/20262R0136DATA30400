import argparse, math, pickle, random
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from utils import set_seed, load_all, split_train, OUT_DIR
from dense import product_text
from fusion import rrf

def query_text(x):
    return " ".join(r["text"] for r in x["reviews"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bert-base-uncased")
    ap.add_argument("--dense_file", default="dense_candidates_outputs_dense_ft_384.pkl")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--qb", type=int, default=4)          
    ap.add_argument("--group", type=int, default=8)       
    ap.add_argument("--neg_top", type=int, default=50)    
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--out", default="outputs/ce")
    args = ap.parse_args()

    set_seed(42)
    catalog, train, _ = load_all()
    tr, _ = split_train(train)
    items = {it["item_id"]: it for it in catalog}
    bm = pickle.load(open(OUT_DIR / "bm25_candidates.pkl", "rb"))["train"]
    de = pickle.load(open(OUT_DIR / args.dense_file, "rb"))["train"]

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps = math.ceil(len(tr) / args.qb)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps * args.epochs), steps * args.epochs)
    rng = random.Random(42)

    model.train()
    for ep in range(args.epochs):
        order = list(range(len(tr)))
        rng.shuffle(order)
        for step, i in enumerate(range(0, len(order), args.qb)):
            batch = [tr[j] for j in order[i:i + args.qb]]
            qs, ds = [], []
            for x in batch:
                fused = rrf([bm[x["query_id"]][0], de[x["query_id"]][0]], [1.0, 1.0], 30)[:args.neg_top]
                negs = [c for c in fused if c != x["item_id"]]
                chosen = [x["item_id"]] + rng.sample(negs, args.group - 1)   # positive is always index 0
                q = query_text(x)
                for c in chosen:
                    qs.append(q)
                    ds.append(product_text(items[c]))

            enc = tok(qs, ds, truncation="longest_first", max_length=args.max_len,
                      padding=True, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits.view(len(batch), args.group).float()
            target = torch.zeros(len(batch), dtype=torch.long, device="cuda")
            loss = F.cross_entropy(logits, target)        

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            if step % 100 == 0:
                print(f"epoch {ep + 1} step {step}/{steps} loss {loss.item():.4f}", flush=True)

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print("Saved model to", args.out, flush=True)

if __name__ == "__main__":
    main()
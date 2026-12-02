import csv, json, random
from pathlib import Path
import numpy as np

DATA_DIR = Path("data")
OUT_DIR = Path("outputs")
TOP_K = 10


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_json(name):
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def load_all():
    return load_json("catalog.json"), load_json("train_gold.json"), load_json("test_queries.json")


def split_train(train, n_dev=2000, seed=42):
    idx = list(range(len(train)))
    random.Random(seed).shuffle(idx)
    return [train[i] for i in idx[n_dev:]], [train[i] for i in idx[:n_dev]]


def recall_at_k(ranked_lists, gold_ids, k=10):
    hits = sum(g in r[:k] for r, g in zip(ranked_lists, gold_ids))
    return hits / len(gold_ids)


def write_submission(query_ids, ranked_lists, path, all_item_ids):
    fields = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for qid, ranked in zip(query_ids, ranked_lists):
            row = list(dict.fromkeys(ranked))[:TOP_K]
            for i in all_item_ids:
                if len(row) == TOP_K:
                    break
                if i not in row:
                    row.append(i)
            w.writerow([qid] + row)
    print(f"Saved {len(query_ids):,} rows -> {path}")
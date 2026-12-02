from utils import set_seed, load_all, split_train, recall_at_k

set_seed(42)
catalog, train, test = load_all()
tr, dev = split_train(train)
print("catalog:", len(catalog), "| train:", len(tr), "| dev:", len(dev), "| test:", len(test))

gold = [x["item_id"] for x in dev]
print("perfect recall (should be 1.0):", recall_at_k([[g] for g in gold], gold))
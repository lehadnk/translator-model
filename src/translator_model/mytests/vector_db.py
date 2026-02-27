import torch

class Db:
    def __init__(self):
        self.keys = []
        self.values = []

    def add_kv_pair(self, k, v):
        self.keys.append(k)
        self.values.append(v)

    def search(self, q):
        keys = torch.tensor(self.keys, dtype=torch.float32)
        query = torch.tensor(q)

        scores = keys @ query
        weights = torch.softmax(scores, dim=0)
        id = torch.argmax(scores)
        return self.values[id], weights, sum(w * v for w, v in zip(weights, self.values))

db = Db()
db.add_kv_pair([0, 1], 1)
db.add_kv_pair([1, 1], 5)
db.add_kv_pair([1, 0], 10)
db.add_kv_pair([0, -1], 15)
print(db.search([0.76, 0.24]))




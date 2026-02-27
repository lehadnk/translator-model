import torch
from torch import optim
from torch.nn import MSELoss


class AttentionSearch():
    def __init__(self):
        self._grades = []
        self._weights = torch.rand((query_dim,grade_dim))
        self._weights.requires_grad = True

    def add_student(self, grades):
        self._grades.append(grades)

    def query(self, query):
        grades = torch.tensor(self._grades, dtype=torch.float32)
        query = torch.tensor(query, dtype=torch.float32) # (2,)

        scores = query @ self._weights @ grades.T
        return scores

query_dim = 2
grade_dim = 3
students = ((9, 3, 2), (4, 8, 3), (5, 5, 9))
queries = [((1, 0), 9.), ((0, 1), 8.)]

asearch = AttentionSearch()
for s in students:
    asearch.add_student(s)

criterion = MSELoss()
optimizer = optim.SGD([asearch._weights], lr=0.1)

for q, y in queries:
    y_pred = queries[torch.argmax(asearch.query(q)).item()][1]
    print(y_pred, y)

for _ in range(500):
    for q, y in queries:
        y = torch.tensor(float(y))          # target как число
        scores = asearch.query(q)            # (N,)
        alpha = torch.softmax(scores, dim=0)

        grades = torch.tensor(asearch._grades, dtype=torch.float32)

        # value: выбираем нужную ось ЯВНО
        if q == (1, 0):                      # аналитическая
            values = grades[:, 0]            # математика
        else:                                # творческая
            values = grades[:, 1]            # литература

        y_pred = (alpha * values).sum()      # дифференцируемый выход

        loss = criterion(y_pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

for q, y in queries:
    y_pred = queries[torch.argmax(asearch.query(q)).item()][1]
    print(y_pred, y)
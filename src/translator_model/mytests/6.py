import torch

X = torch.tensor(([1,2], [2, 1], [3, 0]), dtype=torch.float32)
w = torch.tensor([5, 4, 3], dtype=torch.float32)
y = torch.tensor([0.5, 0.5], dtype=torch.float32)
print(X, w)
# y_pred = X.T @ w
# error = y_pred - y
lr = 0.1
grad = 2.0 / X.shape[1] * (X.T @ w - y)
print(grad)
updated_w = w - lr * grad
#grads = 2 / len(X) * (X.transpose(0, 1)) * (X * w - y)
#print(grads)
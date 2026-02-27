import torch


def linear_regression_step(
    X: torch.Tensor, y: torch.Tensor, w: torch.Tensor, lr: float
) -> torch.Tensor:
    """
    Perform one gradient descent step for linear regression MSE.

    Args:
        X (torch.Tensor): Input matrix of shape [N, D].
        y (torch.Tensor): Target tensor of shape [N].
        w (torch.Tensor): Weight tensor of shape [D].
        lr (float): Learning rate.

    Returns:
        torch.Tensor: Updated weights of shape [D].
    """
    X = X.float()
    y = y.float()
    w = w.float()
    y_pred = X @ w
    errors = y_pred - y
    grads = (2 / X.shape[0]) * errors @ X
    w -= lr * grads
    print(grads.shape, grads)

    return w


X = torch.tensor(((1, 2), (2, 1), (3, 0)), dtype=torch.float32) # (2, 3)
y = torch.tensor((1, 2, 3), dtype=torch.float32)
w = torch.tensor((0.5, 0.5)) # (2,)
lr = 0.1

r = linear_regression_step(X, y, w, lr)
print(r)
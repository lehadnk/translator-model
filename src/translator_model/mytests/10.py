import torch


def solution(data: torch.Tensor, epsilon) -> torch.Tensor:
    return (data - data.mean(dim=0))/(torch.sqrt(data.var(dim=0) + epsilon))

data = torch.tensor(((1., 2.), (3., 4.), (5., 6.)))
eps = 0.00001
print(solution(data, eps))

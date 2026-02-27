import torch
import math
import torch.nn.functional as F

def attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    return torch.softmax((query @ key.T) / math.sqrt(query.shape[-1]), dim=1) @ value

q = torch.tensor(((1.0, 0, 1), (0, 1, 1))).float()
k = torch.tensor(((1.0, 1, 0), (0, 0, 1))).float()
v = torch.tensor(((1.0, 2, 3), (4, 5, 6))).float()
print(attention(q, k, v))
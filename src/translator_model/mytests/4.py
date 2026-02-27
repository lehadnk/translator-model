import torch

d = torch.tensor([1, 1, 1, 1], dtype=float)
d = d.unsqueeze(dim=0) @ torch.rand((4, 1)) # (1, 4) * (4, 1)
print(d.shape, d)
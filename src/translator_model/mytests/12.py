import torch
import torch.nn.functional as F

x = torch.tensor(([1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 1, 0])).float()
y = torch.tensor([1, 0, 1, 0]).float()
mag_x = torch.pow(x, 2).sum(dim=1).sqrt()
mag_y = torch.pow(y, 2).sum(dim=0).sqrt()
sim = (x @ y) / (mag_x * mag_y)

x = F.normalize(x)
y = F.normalize(y, dim=0)
attention = torch.softmax((x @ y) / x.shape[1], dim=0)
print(attention)
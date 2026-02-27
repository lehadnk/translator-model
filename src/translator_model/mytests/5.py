import torch

a = torch.tensor([1, 2, 6, 4], dtype=torch.float32)
k = 3

kernel = torch.ones(1, 1, k) / k
x = a.view(1, 1, -1)
print(x)
#print(x)
#ds = torch.cat((a, torch.ones(len(kernel))), dim=0)  # [2, len(ds)]
#s = torch.conv1d(x, kernel, padding=k//2)

#print(s)

ones = torch.ones_like(x)
print(ones)
norm = torch.conv1d(ones, torch.ones(1,1,k), padding=k//2)
print(norm)
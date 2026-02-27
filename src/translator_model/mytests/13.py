import torch
import math

embeddings = torch.tensor([
    [1, 0, 1, 0], # the
    [1, 1, 0, 1], # cat
    [1, 1, 1, 0], # in
    [1, 1, 1, 1], # the
    [0, 0, 1, 1], # hat
]).float()

q, k, v = embeddings.clone(), embeddings.clone(), embeddings.clone()
attention = torch.softmax((q @ k.transpose(0, 1)) / math.sqrt(embeddings.shape[1]), dim=1)
print(attention)
print(v)
print(attention @ v) # (5x5) x (5x4) -> (5x4)
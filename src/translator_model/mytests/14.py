import math

import torch
import matplotlib.pyplot as plt

d_model = 2
X = torch.tensor([[0.2, 0.8], [0.7, 0.3], [0.5, 0.1], [0.7, -0.1]])

def draw(*tensors):
    colors = ["blue","red","green","orange","purple","brown","cyan","magenta","black",]

    plt.figure()

    for i, tensor in enumerate(tensors):
        points = tensor.detach().cpu().numpy()
        color = colors[i % len(colors)]
        plt.scatter(points[:, 0], points[:, 1], color=color)

    plt.xlim(-1, 1)
    plt.ylim(-1, 1)
    plt.gca().set_aspect("equal", "box")
    plt.show()



def attention(Q, K, V):
    return torch.softmax(Q @ K.T / torch.sqrt(torch.tensor(X.shape[-1])), dim=-1) @ V

attn = attention(X.clone(), X.clone(), X.clone())

def rotate_points(X, angles_rad):
    cos_t = torch.cos(angles_rad)
    sin_t = torch.sin(angles_rad)

    R = torch.stack([
        torch.stack([cos_t, -sin_t], dim=-1),
        torch.stack([sin_t,  cos_t], dim=-1)
    ], dim=-2)

    return torch.bmm(X.unsqueeze(1), R).squeeze(1)

def build_rope_cache(seq_len, dim, device=None):
    assert dim % 2 == 0

    pos = torch.arange(seq_len, device=device).float()
    freqs = torch.arange(0, dim, 2, device=device).float()
    inv_freq = 1.0 / (10000 ** (freqs / dim))

    angles = torch.outer(pos, inv_freq)  # (seq_len, dim/2)

    cos = torch.cos(angles)
    sin = torch.sin(angles)

    return cos, sin

rot_tensor = torch.arange(0, X.shape[0])
rot_attn = attention(rotate_points(X.clone(), rot_tensor), rotate_points(X.clone(), rot_tensor), X.clone())
print(X, attn, rot_attn)
draw(X, attn, rot_attn)
#raw_attn = X.clone() @ X.clone().T / torch.sqrt(torch.tensor(X.shape[-1]))
#sftmx = torch.softmax(raw_attn, dim=1)
#attn_scores = sftmx @ X.clone()
#draw(X, raw_attn, sftmx, attn_scores)
#Y = rotate_points(X, rot_tensor)
#draw(X, Y)

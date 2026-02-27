from abc import ABC

import torch
from torch import nn, Tensor
from torch.nn import Dropout, Linear

class PositionalEncoder(ABC):
    def forward(self, x: Tensor):
        ...

    def process_mha(self, q, k, v):
        ...

class RotaryPositionalEncoder(nn.Module, PositionalEncoder):
    def __init__(self, d_len: int, seq_len: int, n: int = 10_000):
        super().__init__()
        freq = 1 / (n ** (torch.arange(0, d_len, 2, dtype=torch.float32) / d_len)) # (d/2,)
        pos = torch.arange(seq_len)
        angles = pos[:, None] * freq[None, :]

        self.register_buffer("sin_t", torch.sin(angles).unsqueeze(0))
        self.register_buffer("cos_t", torch.cos(angles).unsqueeze(0))

    def process_mha(self, q, k, v):
        return self.forward(q), self.forward(k), v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)

        cos = self.cos_t[:, :seq_len, :]
        sin = self.sin_t[:, :seq_len, :]

        x1 = x[..., ::2]
        x2 = x[..., 1::2]

        x_rotated_even = x1 * cos - x2 * sin
        x_rotated_odd = x1 * sin + x2 * cos

        return torch.stack((x_rotated_even, x_rotated_odd), dim=-1).flatten(-2)

class SinusoidalPositionalEncoder(nn.Module, PositionalEncoder):
    def __init__(
        self, dropout: float, input_embedding_len: int, seq_len: int, n: int = 10_000
    ):
        super().__init__()
        self.seq_len = seq_len
        self.input_embedding_len = input_embedding_len
        self.n = n
        self.dropout = Dropout(dropout)

        position = torch.arange(0, self.seq_len).unsqueeze(1)  # (seq_len, 1)
        div = self.n ** (
            torch.arange(0, self.input_embedding_len, 2) / self.input_embedding_len
        )  # (d_model)

        pe = torch.zeros((self.seq_len, self.input_embedding_len))
        pe[:, 0::2] = torch.sin(position / div)
        pe[:, 1::2] = torch.cos(position / div)
        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def process_mha(self, q, k, v):
        return q, k, v

    def forward(self, x):
        x = x + self.pe[:, : x.shape[1], :]
        return self.dropout(x)
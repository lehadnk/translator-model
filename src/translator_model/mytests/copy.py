import random
from typing import Iterator, Tuple

import torch
from torch import nn, Tensor
from torch.nn import Embedding

from translator_model.domain.model import SinusoidalPositionalEncoder

COPY_ID = 10
PAD_ID = 11
vocab_size = 10 + 2
embedding_dim = 32
seq_len = 12
epochs = 1_000
batch_size = 64
dropout = 0
encoders = 2
heads = 4
lr=1e-3

def random_list_of_len(l: int):
    return [random.randint(0, 9) for _ in range(l)]

def dataset_generator(cnt: int) -> Iterator[Tuple[Tensor, Tensor]]:
    i = 0
    max_len = 12

    while i < cnt:
        noise = random_list_of_len(random.randint(2, 6))
        payload = random_list_of_len(random.randint(2, 5))

        input_seq = noise + [COPY_ID] + payload
        target_seq = payload.copy()

        input_seq = input_seq[:max_len]
        target_seq = target_seq[:max_len]

        input_seq += [PAD_ID] * (max_len - len(input_seq))
        target_seq += [PAD_ID] * (max_len - len(target_seq))

        yield (
            torch.tensor(input_seq, dtype=torch.long),
            torch.tensor(target_seq, dtype=torch.long),
        )

        i += 1

class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Sequential(
            Embedding(num_embeddings=vocab_size, embedding_dim=embedding_dim),
            SinusoidalPositionalEncoder(dropout, embedding_dim, seq_len),
        )
        self.encoders = nn.ModuleList(
            [Encoder() for _ in range(encoders)]
        )
        self.ff = nn.Linear(embedding_dim, vocab_size)

    def forward(self, x: Tensor) -> Tensor:
        mask = x == PAD_ID
        x = self.input(x)
        for encoder in self.encoders:
            x = encoder(x, mask)
        return self.ff(x)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(embedding_dim, heads, batch_first=True)
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim)
        )
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        attn_out, _ = self.self_attention(x, x, x, key_padding_mask=mask)
        x = x + attn_out
        x = self.norm1(x)

        ff_out = self.feed_forward(x)
        x = x + ff_out
        x = self.norm2(x)
        return x

transformer = Transformer()
criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
optimizer = torch.optim.Adam(transformer.parameters(), lr=lr)

for _ in range(epochs):
    batch = list(dataset_generator(batch_size))
    X = torch.stack([x for x, _ in batch])
    Y = torch.stack([y for _, y in batch])

    optimizer.zero_grad()
    logits = transformer(X)  # [B, L, V]

    B, L, V = logits.shape
    loss = criterion(
        logits.view(B * L, V),
        Y.view(B * L)
    )

    loss.backward()
    optimizer.step()

    print(loss.item())

transformer.eval()
with torch.no_grad():
    batch = list(dataset_generator(batch_size))
    X = torch.stack([x for x, _ in batch])
    Y = torch.stack([y for _, y in batch])

    logits = transformer(X)           # [B, L, V]
    preds = logits.argmax(dim=-1)     # [B, L]

    for i in range(len(X)):
        mask = Y[i] != PAD_ID

        print("input :", X[i])
        print("target:", Y[i][mask])
        print("pred  :", preds[i][mask])
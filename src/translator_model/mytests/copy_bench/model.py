import math

from torch import nn, Tensor
from torch.nn import Embedding, Dropout, Linear

from translator_model.mytests.copy_bench.const import VOCAB_SIZE, PAD_ID
from translator_model.mytests.copy_bench.positional_encoders import PositionalEncoder


class Transformer(nn.Module):
    def __init__(self, pe: PositionalEncoder, encoders, d_len: int):
        super().__init__()
        self.input = nn.Sequential(
            Embedding(num_embeddings=VOCAB_SIZE, embedding_dim=d_len),
            pe,
        )
        self.encoders = nn.ModuleList(encoders)
        self.ff = nn.Linear(d_len, VOCAB_SIZE)

    def forward(self, x: Tensor) -> Tensor:
        mask = x == PAD_ID
        x = self.input(x)
        for encoder in self.encoders:
            x = encoder(x, mask)
        return self.ff(x)

class Encoder(nn.Module):
    def __init__(self, sa: MultiHeadAttention, d_len: int):
        super().__init__()
        self.self_attention = sa
        self.feed_forward = nn.Sequential(
            nn.Linear(d_len, d_len),
            nn.ReLU(),
            nn.Linear(d_len, d_len)
        )
        self.norm1 = nn.LayerNorm(d_len)
        self.norm2 = nn.LayerNorm(d_len)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        attn_out = self.self_attention(x, x, x, mask)
        x = x + attn_out
        x = self.norm1(x)

        ff_out = self.feed_forward(x)
        x = x + ff_out
        x = self.norm2(x)
        return x

class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        pe: PositionalEncoder,
        dropout: float,
        d_len: int,
        head_count: int = 4,
    ):
        super().__init__()
        self.pe = pe
        self.dropout = Dropout(dropout)

        self.query_linear = Linear(d_len, d_len)
        self.key_linear = Linear(d_len, d_len)
        self.value_linear = Linear(d_len, d_len)

        assert d_len % head_count == 0
        self.input_embedding_len = d_len
        self.head_cnt = head_count
        self.head_len = d_len // head_count

        self.out_linear = Linear(d_len, d_len)

    def attention(self, q, k, v, mask):
        attention_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_len)
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(2)  # (batch, 1, 1, seq)
            attention_scores = attention_scores.masked_fill(mask, -1e9)

        attention_scores = attention_scores.softmax(
            dim=-1
        )  # (batch, h, seq, seq) # Apply softmax
        if self.dropout is not None:
            attention_scores = self.dropout(attention_scores)

        return attention_scores @ v

    def forward(self, q, k, v, mask):
        q = self.query_linear(q)
        k = self.key_linear(k)
        v = self.value_linear(v)

        q, k, v = self.pe.process_mha(q, k, v)

        q = q.view(q.shape[0], q.shape[1], self.head_cnt, self.head_len).transpose(1, 2)
        k = k.view(k.shape[0], k.shape[1], self.head_cnt, self.head_len).transpose(1, 2)
        v = v.view(v.shape[0], v.shape[1], self.head_cnt, self.head_len).transpose(1, 2)

        x = self.attention(q, k, v, mask)  # (batch_size, head_cnt, seq_len, head_len)
        x = (
            x.transpose(1, 2)
            .contiguous()
            .view(x.shape[0], -1, self.input_embedding_len)
        )  # (batch_size, seq_len, input_embedding_len)

        return self.out_linear(x)
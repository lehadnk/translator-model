import math
from typing import Optional, Callable

import torch
from torch import nn
from torch.nn import Dropout, Linear


class InputEmbedding(nn.Module):
    def __init__(self, input_embedding_len: int, vocab_size: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, input_embedding_len)
        self.input_embedding_len_sqrt = math.sqrt(input_embedding_len)

    def forward(self, x):
        return self.embedding(x) * self.input_embedding_len_sqrt


class SinusoidalPositionalEncoder(nn.Module):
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

    def forward(self, x):
        """
        :param x: (batch_size, seq_len, input_embedding_len)
        :return: (batch_size, seq_len, input_embedding_len)
        """
        x = x + self.pe[:, : x.shape[1], :]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        dropout: float,
        input_embedding_len: int,
        head_count: int = 4,
    ):
        super().__init__()
        self.dropout = Dropout(dropout)

        self.query_linear = Linear(input_embedding_len, input_embedding_len)
        self.key_linear = Linear(input_embedding_len, input_embedding_len)
        self.value_linear = Linear(input_embedding_len, input_embedding_len)

        assert input_embedding_len % head_count == 0
        self.input_embedding_len = input_embedding_len
        self.head_cnt = head_count
        self.head_len = input_embedding_len // head_count

        self.out_linear = Linear(input_embedding_len, input_embedding_len)

    def attention(self, q, k, v, mask):
        """
        :param q: (batch_size, head_count, seq_len, head_len)
        :param k: (batch_size, head_count, seq_len, head_len)
        :param v: (batch_size, head_count, seq_len, head_len)
        :param mask: (seq_len, seq_len)
        :return: (batch_size, seq_len, input_embedding_len)
        """
        attention_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_len)
        if mask is not None:
            attention_scores.masked_fill_(mask == 0, -1e9)

        attention_scores = attention_scores.softmax(
            dim=-1
        )  # (batch, h, seq, seq) # Apply softmax
        if self.dropout is not None:
            attention_scores = self.dropout(attention_scores)

        return attention_scores @ v

    def forward(self, q, k, v, mask: Optional = None):
        """
        :param x: (batch_size, seq_len, input_embedding_len)
        :return: (batch_size, seq_len, input_embedding_len)
        """
        q = self.query_linear(q)
        k = self.key_linear(k)
        v = self.value_linear(v)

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


# class AddNorm(nn.Module):
#     def __init__(self, input_embedding_len: int) -> None:
#         super().__init__()
#         self.eps = 10 ** -6
#         self.alpha = nn.Parameter(torch.ones(input_embedding_len))
#         self.bias = nn.Parameter(torch.zeros(input_embedding_len))
#
#     def forward(self, x):
#         mean = x.mean(dim=-1, keepdim=True)  # (batch, seq_len, 1)
#         std = x.std(dim=-1, keepdim=True)  # (batch, seq_len, 1)
#         return self.alpha * (x - mean) / (std + self.eps) + self.bias


class FeedForwardBlock(nn.Module):
    def __init__(self, dropout: float, input_embedding_len: int, d_ff: int) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(input_embedding_len, d_ff)
        self.dropout = Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, input_embedding_len)

    def forward(self, x):
        # noqa: E501 (batch_size, seq_len, d_model) --> (batch_size, seq_len, d_ff) --> (batch_size, seq_len, input_embedding_len)
        return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))


class LayerNormalization(nn.Module):
    def __init__(self, input_embedding_len: int) -> None:
        super().__init__()
        self.eps = 10**-6
        self.alpha = nn.Parameter(
            torch.ones(input_embedding_len)
        )  # alpha (multiplicative) is a learnable parameter
        self.bias = nn.Parameter(
            torch.zeros(input_embedding_len)
        )  # bias (additive) is a learnable parameter

    def forward(self, x):
        # x: (batch, seq, hidden_size)
        # Keep the dimension for broadcasting
        mean = x.mean(dim=-1, keepdim=True)  # (batch, seq, 1)
        # Keep the dimension for broadcasting
        std = x.std(dim=-1, keepdim=True)  # (batch, seq, 1)
        # eps is to prevent dividing by zero or when std is very small
        return self.alpha * (x - mean) / (std + self.eps) + self.bias


class ResidualConnection(nn.Module):
    def __init__(self, input_embedding_len: int, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization(input_embedding_len)

    def forward(self, x, sublayer: Callable):
        return x + self.dropout(sublayer(self.norm(x)))


class EncoderBlock(nn.Module):
    def __init__(
        self,
        mha: MultiHeadAttention,
        residual_1: ResidualConnection,
        feed_forward: FeedForwardBlock,
        residual_2: ResidualConnection,
    ):
        super().__init__()
        self.mha = mha
        self.residual_1 = residual_1
        self.feed_forward = feed_forward
        self.residual_2 = residual_2

    def forward(self, x, mask=None):
        """
        :param x: (batch_size, seq_len, input_embedding_len)
        :param mask: (batch_size, seq_len, input_embedding_len)
        :return:
        """
        x = self.residual_1(x, lambda x: self.mha(x, x, x, mask))
        x = self.residual_2(x, self.feed_forward)
        return x


class Encoder(nn.Module):
    def __init__(self, embedding_len: int, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(embedding_len)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)

        return self.norm(x)


class DecoderBlock(nn.Module):
    def __init__(
        self,
        self_attention: MultiHeadAttention,
        residual_1: ResidualConnection,
        cross_attention: MultiHeadAttention,
        residual_2: ResidualConnection,
        ff: FeedForwardBlock,
        residual_3: ResidualConnection,
    ):
        super().__init__()
        self.self_attention = self_attention
        self.residual_1 = residual_1
        self.cross_attention = cross_attention
        self.residual_2 = residual_2
        self.ff = ff
        self.residual_3 = residual_3

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        x = self.residual_1(x, lambda x: self.self_attention(x, x, x, tgt_mask))
        x = self.residual_2(
            x,
            lambda x: self.cross_attention(x, encoder_output, encoder_output, src_mask),
        )
        x = self.residual_3(x, self.ff)
        return x


class Decoder(nn.Module):
    def __init__(self, features: int, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(features)

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)

        return self.norm(x)


class ProjectionLayer(nn.Module):
    def __init__(self, d_model, vocab_size) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x) -> None:
        # (batch, seq, d_model) --> (batch, seq, vocab_size)
        return self.proj(x)


class TransformerTranslator(nn.Module):
    def __init__(
        self,
        encoder: Encoder,
        decoder: Decoder,
        src_embed: InputEmbedding,
        tgt_embed: InputEmbedding,
        src_pos: SinusoidalPositionalEncoder,
        tgt_pos: SinusoidalPositionalEncoder,
        projection_layer: ProjectionLayer,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.projection_layer = projection_layer

    def encode(self, src, src_mask):
        # (batch, seq, d_model)
        src = self.src_embed(src)
        src = self.src_pos(src)
        return self.encoder(src, src_mask)

    def decode(
        self,
        encoder_output: torch.Tensor,
        src_mask: torch.Tensor,
        tgt: torch.Tensor,
        tgt_mask: torch.Tensor,
    ):
        # (batch, seq, d_model)
        tgt = self.tgt_embed(tgt)
        tgt = self.tgt_pos(tgt)
        return self.decoder(tgt, encoder_output, src_mask, tgt_mask)

    def project(self, x):
        # (batch, seq, vocab_size)
        return self.projection_layer(x)

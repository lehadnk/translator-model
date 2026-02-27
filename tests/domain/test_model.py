import torch
from torch import nn
from torch.nn import Dropout

from src.translator_model.domain.model import (
    InputEmbedding,
    SinusoidalPositionalEncoder,
    MultiHeadAttention,
    EncoderBlock,
    DecoderBlock,
    Encoder,
    Decoder,
)
from translator_model.domain.model import (
    ResidualConnection,
    FeedForwardBlock,
    TransformerTranslator,
    ProjectionLayer,
)
from translator_model.domain.util import pad_to_len


def test_input_embedding_layer():
    vocab_size = 10
    input_tokens = torch.randint(0, vocab_size, (5,), dtype=torch.long)

    embedding_layer = InputEmbedding(4, vocab_size)
    embeddings = embedding_layer(input_tokens)

    assert embeddings.shape == (5, 4)


def test_positional_encoder():
    seq_len = 20
    input_embeddings_len = 8
    embeddings = torch.rand((8, seq_len, input_embeddings_len))

    encoder = SinusoidalPositionalEncoder(Dropout(0.2), input_embeddings_len, seq_len)
    pe = encoder.forward(embeddings)

    assert pe.shape == (8, seq_len, input_embeddings_len)


def test_multihead_attention_attention():
    input_embedding_len = 512
    head_count = 4
    mha = MultiHeadAttention(0.2, input_embedding_len, head_count)

    q = torch.rand(8, 350, input_embedding_len)
    k = torch.rand(8, 350, input_embedding_len)
    v = torch.rand(8, 350, input_embedding_len)
    mask = torch.ones(350, 350)
    mask[:2, :] = 0

    x = mha.attention(q, k, v, mask)
    assert x.shape == (8, 350, input_embedding_len)


def test_multihead_attention_forward():
    input_embedding_len = 512
    head_count = 4
    mha = MultiHeadAttention(0.2, input_embedding_len, head_count)

    x = torch.rand(4, 20, input_embedding_len)
    x = mha(x, x, x)

    assert x.shape == (4, 20, input_embedding_len)


def test_encoder_block():
    input_embedding_len = 512
    ff_len = 2048
    mha = MultiHeadAttention(0.2, input_embedding_len, 4)
    encoder_block = EncoderBlock(
        mha,
        ResidualConnection(input_embedding_len, 0.2),
        FeedForwardBlock(0.2, input_embedding_len, ff_len),
        ResidualConnection(input_embedding_len, 0.2),
    )

    x = torch.rand(8, 30, input_embedding_len)
    x = encoder_block.forward(x)

    assert x.shape == (8, 30, input_embedding_len)


def test_decoder_block():
    output_embedding_len = 512
    decoder_block = DecoderBlock(
        MultiHeadAttention(0.2, output_embedding_len, 4),
        ResidualConnection(output_embedding_len, 0.2),
        MultiHeadAttention(0.2, output_embedding_len, 4),
        ResidualConnection(output_embedding_len, 0.2),
        FeedForwardBlock(0.2, output_embedding_len, 2048),
        ResidualConnection(output_embedding_len, 0.2),
    )

    encoder_out = torch.rand(8, 30, output_embedding_len)
    x = torch.rand(8, 30, output_embedding_len)
    x = decoder_block.forward(x, encoder_out, None, None)

    assert x.shape == (8, 30, 512)


def test_transformer():
    embedding_len = 512
    seq_len = 30
    ff_len = 2048
    vocab_size = 100

    mha = MultiHeadAttention(0.2, embedding_len, 4)
    encoder_block = EncoderBlock(
        mha,
        ResidualConnection(embedding_len, 0.2),
        FeedForwardBlock(0.2, embedding_len, ff_len),
        ResidualConnection(embedding_len, 0.2),
    )

    decoder_block = DecoderBlock(
        MultiHeadAttention(0.2, embedding_len, 4),
        ResidualConnection(embedding_len, 0.2),
        MultiHeadAttention(0.2, embedding_len, 4),
        ResidualConnection(embedding_len, 0.2),
        FeedForwardBlock(0.2, embedding_len, ff_len),
        ResidualConnection(embedding_len, 0.2),
    )

    transformer = TransformerTranslator(
        Encoder(embedding_len, nn.ModuleList([encoder_block])),
        Decoder(
            embedding_len,
            nn.ModuleList([decoder_block]),
        ),
        InputEmbedding(embedding_len, vocab_size),
        InputEmbedding(embedding_len, vocab_size),
        SinusoidalPositionalEncoder(0.2, embedding_len, seq_len),
        SinusoidalPositionalEncoder(0.2, embedding_len, seq_len),
        ProjectionLayer(embedding_len, vocab_size),
    )

    input_tokens = torch.randint(0, vocab_size, (5,), dtype=torch.long)
    input_tokens, src_mask = pad_to_len(input_tokens, seq_len, 0)

    output_tokens = torch.randint(0, vocab_size, (5,), dtype=torch.long)
    output_tokens, tgt_mask = pad_to_len(output_tokens, seq_len, 0)

    encoder_output = transformer.encode(input_tokens, src_mask)
    transformer.decode(encoder_output, src_mask, output_tokens, tgt_mask)

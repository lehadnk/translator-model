from torch import nn

from translator_model.domain.model import (
    MultiHeadAttention,
    EncoderBlock,
    DecoderBlock,
    ResidualConnection,
    FeedForwardBlock,
    Encoder,
    Decoder,
    InputEmbedding,
    SinusoidalPositionalEncoder,
    ProjectionLayer,
    TransformerTranslator,
)


def create_transformer_translator(
    embedding_len: int,
    ff_len: int,
    vocab_size: int,
    seq_len: int,
    dropout: float,
    head_count: int,
):
    mha = MultiHeadAttention(dropout, embedding_len, head_count)
    encoder_block = EncoderBlock(
        mha,
        ResidualConnection(embedding_len, dropout),
        FeedForwardBlock(dropout, embedding_len, ff_len),
        ResidualConnection(embedding_len, dropout),
    )

    decoder_block = DecoderBlock(
        MultiHeadAttention(dropout, embedding_len, head_count),
        ResidualConnection(embedding_len, dropout),
        MultiHeadAttention(dropout, embedding_len, head_count),
        ResidualConnection(embedding_len, dropout),
        FeedForwardBlock(dropout, embedding_len, ff_len),
        ResidualConnection(embedding_len, dropout),
    )

    transformer = TransformerTranslator(
        Encoder(embedding_len, nn.ModuleList([encoder_block])),
        Decoder(
            embedding_len,
            nn.ModuleList([decoder_block]),
        ),
        InputEmbedding(embedding_len, vocab_size),
        InputEmbedding(embedding_len, vocab_size),
        SinusoidalPositionalEncoder(dropout, embedding_len, seq_len),
        SinusoidalPositionalEncoder(dropout, embedding_len, seq_len),
        ProjectionLayer(embedding_len, vocab_size),
    )

    return transformer

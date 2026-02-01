from os import unlink

from sentencepiece import SentencePieceProcessor

from translator_model.adapter.dataset_loader import create_translation_pairs_generator
from translator_model.adapter.iterators import NoOpProgress
from translator_model.domain.dataset import StreamingTranslationDataset
from translator_model.domain.factories import create_transformer_translator
from translator_model.domain.tokenizer import train_tokenizer, Tokenizer
from translator_model.domain.train import train_model


def test_train():
    vocab_size = 19
    seq_len = 256
    model = create_transformer_translator(512, 2048, vocab_size, seq_len, 0.2, 4)

    ds_url = "hf://datasets/Helsinki-NLP/opus_books/en-ru/train-00000-of-00001.parquet"
    sp_iterator = create_translation_pairs_generator(ds_url, 500)
    train_iterator = create_translation_pairs_generator(ds_url, 500)
    tokenizer_filename = train_tokenizer(sp_iterator, vocab_size)
    progress = NoOpProgress()
    try:
        spp = SentencePieceProcessor()
        spp.load(tokenizer_filename)
        ds = StreamingTranslationDataset(
            tokenizer=Tokenizer(spp),
            dataset_iterator=train_iterator,
            seq_len=seq_len,
            buffer_size=10_000,
        )

        train_model(model, ds, progress, 0.01, "cpu", 2, 50)
    finally:
        unlink(tokenizer_filename)

    assert progress.loss is not None

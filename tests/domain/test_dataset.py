from os import unlink

from sentencepiece import SentencePieceProcessor

from translator_model.adapter.dataset_loader import create_translation_pairs_generator
from translator_model.domain.dataset import StreamingTranslationDataset
from translator_model.domain.tokenizer import Tokenizer, train_tokenizer


def test_dataset():
    ds_url = "hf://datasets/Helsinki-NLP/opus_books/en-ru/train-00000-of-00001.parquet"
    tokenizer_iterator = create_translation_pairs_generator(ds_url)
    ds_iterator = create_translation_pairs_generator(ds_url)
    tokenizer_filename = train_tokenizer(tokenizer_iterator, 1_000)
    try:
        spp = SentencePieceProcessor()
        spp.load(tokenizer_filename)
        ds = StreamingTranslationDataset(
            tokenizer=Tokenizer(spp),
            dataset_iterator=ds_iterator,
            seq_len=120,
            buffer_size=10_000,
        )

        cnt = 5
        for item in ds:
            assert item.encoder_in.shape == (120,)
            assert item.decoder_in.shape == (120,)
            assert item.encoder_in[0] == ds.tokenizer.bos_id
            assert (
                item.decoder_in[-1] == ds.tokenizer.eos_id
                or item.decoder_in[-1] == ds.tokenizer.pad_id
            )

            cnt -= 1
            if cnt == 0:
                break
    finally:
        unlink(tokenizer_filename)

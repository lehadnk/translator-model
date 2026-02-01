from os import unlink

import sentencepiece as sp
from faker import Faker

from translator_model.adapter.dataset_loader import create_translation_pairs_generator
from translator_model.domain.tokenizer import train_tokenizer


def test_train_and_use_tokenizer():
    faker = Faker()
    ds_url = "hf://datasets/Helsinki-NLP/opus_books/en-ru/train-00000-of-00001.parquet"
    generator = create_translation_pairs_generator(ds_url)
    filename = train_tokenizer(generator, 1000)

    spp = sp.SentencePieceProcessor()
    spp.load(filename)

    tokens = spp.encode(faker.text(100), out_type=int)
    assert len(tokens) > 0
    unlink(filename)

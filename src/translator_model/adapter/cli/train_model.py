import uuid
from os import unlink

import torch
from sentencepiece import SentencePieceProcessor

from translator_model.adapter.dataset_loader import (
    create_translation_pairs_generator,
    get_rows_total,
)
from translator_model.adapter.iterators import TqdmProgress
from translator_model.domain.dataset import StreamingTranslationDataset
from translator_model.domain.factories import create_transformer_translator
from translator_model.domain.tokenizer import train_tokenizer, Tokenizer
from translator_model.domain.train import train_model, save_model

device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.has_mps or torch.backends.mps.is_available() else "cpu"
)
print("Using device:", device)
if device == "cuda":
    print(f"Device name: {torch.cuda.get_device_name(device.index)}")
    print(
        f"Device memory: {torch.cuda.get_device_properties(device.index).total_memory / 1024 ** 3} GB"  # noqa: E501
    )

vocab_size = 1000
seq_len = 256
embedding_dim = 512
ff_len = 2048
heads = 4
dropout = 0.2
buffer_size = 50_000
batch_size = 50
epochs = 2
lr = 0.01

save_path = f"/tmp/model_{uuid.uuid4().hex}.pt"

model = create_transformer_translator(
    embedding_dim, ff_len, vocab_size, seq_len, dropout, heads
)
model.to(device)

ds_url = "hf://datasets/Helsinki-NLP/opus_books/en-ru/train-00000-of-00001.parquet"
sp_iterator = create_translation_pairs_generator(ds_url)
train_iterator = create_translation_pairs_generator(ds_url)
tokenizer_filename = train_tokenizer(sp_iterator, vocab_size)
progress = TqdmProgress(batch_size=batch_size, total=get_rows_total(ds_url))
try:
    spp = SentencePieceProcessor()
    spp.load(tokenizer_filename)
    ds = StreamingTranslationDataset(
        tokenizer=Tokenizer(spp),
        dataset_iterator=train_iterator,
        seq_len=seq_len,
        buffer_size=buffer_size,
    )

    train_model(model, ds, progress, lr, device, epochs, batch_size)
finally:
    unlink(tokenizer_filename)

save_model(model, save_path, epochs)

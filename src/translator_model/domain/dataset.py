import random
from dataclasses import dataclass
from logging import Logger
from typing import Tuple, Iterator, Generator

import torch
from torch.utils.data import IterableDataset

from translator_model.domain.tokenizer import Tokenizer

logger = Logger(__name__)


def causal_mask(size):
    mask = torch.triu(torch.ones((1, size, size)), diagonal=1).type(torch.int)
    return mask == 0


@dataclass
class DatasetItem:
    encoder_in: torch.Tensor
    encoder_mask: torch.Tensor
    decoder_in: torch.Tensor
    decoder_mask: torch.Tensor
    label: torch.Tensor
    src_text: str
    out_text: str


class StreamingTranslationDataset(IterableDataset):
    def __init__(
        self,
        tokenizer: Tokenizer,
        dataset_iterator: Iterator[Tuple[str, str]],
        seq_len: int,
        buffer_size=10_000,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.dataset_iterator = dataset_iterator
        self.buffer_size = buffer_size
        self.seq_len = seq_len

    def __iter__(self) -> Generator[DatasetItem]:
        buffer = []
        for item in self.dataset_iterator:
            buffer.append(item)
            if len(buffer) >= self.buffer_size:
                idx = random.randrange(len(buffer))
                item = self.process(buffer.pop(idx))
                if item is None:
                    continue

                yield item

        while buffer:
            idx = random.randrange(len(buffer))
            item = self.process(buffer.pop(idx))
            if item is None:
                continue

            yield item

    def process(self, item: Tuple[str, str]) -> DatasetItem | None:
        src_tokens = (
            [self.tokenizer.bos_id]
            + self.tokenizer.tokenize(item[0])
            + [self.tokenizer.eos_id]
        )
        out_tokens = self.tokenizer.tokenize(item[1])

        enc_num_padding_tokens = self.seq_len - len(src_tokens)
        dec_num_padding_tokens = self.seq_len - (
            len(out_tokens) + 1
        )  # +1 под BOS / EOS

        if enc_num_padding_tokens < 0 or dec_num_padding_tokens < 0:
            logger.debug(f"Sentence pair is too long: {item[0]} / {item[1]}")
            return None

        encoder_input = torch.cat(
            [
                torch.tensor(src_tokens, dtype=torch.int64),
                torch.tensor(
                    [self.tokenizer.pad_id] * enc_num_padding_tokens, dtype=torch.int64
                ),
            ],
            dim=0,
        )

        decoder_input = torch.cat(
            [
                torch.tensor([self.tokenizer.bos_id] + out_tokens, dtype=torch.int64),
                torch.tensor(
                    [self.tokenizer.pad_id] * dec_num_padding_tokens, dtype=torch.int64
                ),
            ],
            dim=0,
        )

        label = torch.cat(
            [
                torch.tensor(out_tokens + [self.tokenizer.eos_id], dtype=torch.int64),
                torch.tensor(
                    [self.tokenizer.pad_id] * dec_num_padding_tokens, dtype=torch.int64
                ),
            ],
            dim=0,
        )

        return DatasetItem(
            encoder_in=encoder_input,
            encoder_mask=(encoder_input != self.tokenizer.pad_id)
            .unsqueeze(0)
            .unsqueeze(0)
            .int(),
            decoder_in=decoder_input,
            decoder_mask=(decoder_input != self.tokenizer.pad_id).unsqueeze(0).int()
            & causal_mask(decoder_input.size(0)),
            label=label,
            src_text=item[0],
            out_text=item[1],
        )

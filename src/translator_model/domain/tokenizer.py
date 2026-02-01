import time
from typing import Iterator, Tuple

import sentencepiece as spm
from sentencepiece import SentencePieceProcessor


class Tokenizer:
    def __init__(self, processor: SentencePieceProcessor):
        self.processor = processor

        self.bos_id = self.processor.bos_id()
        self.pad_id = self.processor.pad_id()
        self.eos_id = self.processor.eos_id()

    def tokenize(self, input: str) -> list[int]:
        return self.processor.encode(input.strip())

    def detokenize(self, input: list[int]) -> str:
        return self.processor.decode(input)

    def vocab_size(self) -> int:
        return self.processor.vocab_size()


def train_tokenizer(dataset_iterator: Iterator[Tuple[str, str]], vocab_size: int):
    with open("/tmp/tokens.txt", "w", encoding="utf-8") as f:
        for en, ru in dataset_iterator:
            f.write(ru + "\n")
            f.write(en + "\n")

    model_name = "/tmp/sentencepiece_" + time.strftime("%H-%M-%S")

    spm.SentencePieceTrainer.train(
        input="/tmp/tokens.txt",
        model_prefix=model_name,
        vocab_size=vocab_size,
        model_type="unigram",
        character_coverage=0.9995,
        normalization_rule_name="nmt_nfkc_cf",
        train_extremely_large_corpus=True,
        input_sentence_size=10_000_000,
        shuffle_input_sentence=True,
        bos_id=1,
        eos_id=2,
        pad_id=3,
    )

    return model_name + ".model"

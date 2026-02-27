from typing import List

import torch
from torch.utils.data import Dataset

seq_len = 8

data = (
    ('привет', 'hello'),
    ('мое имя', 'my name'),
    ('как тебя зовут', 'what is your name'),
    ('пока', 'good bye')
)

class TestTokenizer():
    def __init__(self, dataset):
        self.dataset = dataset
        self.token2idx_ru = {}
        self.token2idx_en = {}
        self.idx2token_ru = {}
        self.idx2token_en = {}
        self.out_vocab_size = 0

        self.__create_token_mappings()

    def __create_token_mappings(self):
        for ru, en in self.dataset:
            ru_tokens = ru.split()
            en_tokens = en.split()

            for token in ru_tokens:
                if token not in self.token2idx_ru:
                    next_id = len(self.token2idx_ru)
                    self.token2idx_ru[token] = next_id
                    self.idx2token_ru[next_id] = token

            for token in en_tokens:
                if token not in self.token2idx_en:
                    next_id = len(self.token2idx_en)
                    self.token2idx_en[token] = next_id
                    self.idx2token_en[next_id] = token
                    self.out_vocab_size += 1

    def encode(self, lang: str, s: str):
        dictionary = self.token2idx_ru if lang == 'ru' else self.token2idx_en
        return [dictionary[word] for word in s.split()]

    def decode(self, lang: str, tokens: List[int]):
        dictionary = self.idx2token_ru if lang == 'ru' else self.idx2token_en
        return " ".join([dictionary[token] for token in tokens])

class TestDataset(Dataset):
    def __init__(self, data, tokenizer: TestTokenizer):
        self.data = data
        self.data_len = len(data)
        self.tokenizer = tokenizer

    def __len__(self):
        return self.data_len

    def __getitem__(self, item):
        src_text, out_text = self.data[item]

        encoder_in = torch.tensor(self.tokenizer.encode("ru", src_text))
        encoder_pad_len = seq_len - len(encoder_in)
        encoder_in = torch.cat([encoder_in, torch.tensor([0] * encoder_pad_len)])
        decoder_in = torch.tensor(self.tokenizer.encode("en", out_text))
        decoder_pad_len = seq_len - len(decoder_in)
        decoder_in = torch.cat([decoder_in, torch.tensor([0] * decoder_pad_len)])

        return {
            "encoder_in": encoder_in,
            "encoder_mask": 0,
            "decoder_in": decoder_in,
            "decoder_mask": 0,
            "label": 0,
            "src_text": src_text,
            "out_text": out_text,
        }

tokenizer = TestTokenizer(data)
dataset = TestDataset(data, tokenizer)
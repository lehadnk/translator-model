import torch
from numpy import dtype
from torch.utils.data import DataLoader

from translator_model.test.model import TestTransformerModel
from ds import tokenizer, dataset, data, seq_len

model = TestTransformerModel(seq_len, tokenizer.out_vocab_size)
loader = DataLoader(dataset, batch_size=2)

for batch in loader: # (B, seq)
    #print(batch)
    pass

for ru, en in data:
    input_tokens = torch.tensor(tokenizer.encode("ru", ru), dtype=float)
    logits = model(input_tokens)
    print(logits)
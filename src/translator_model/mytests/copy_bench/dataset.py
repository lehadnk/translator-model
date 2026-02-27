import random
from typing import Tuple

import torch
from torch import Tensor
from torch.utils.data import Dataset


import random
from typing import Tuple

import torch
from torch import Tensor
from torch.utils.data import Dataset


import random
from typing import Tuple

import torch
from torch import Tensor
from torch.utils.data import Dataset


import random
from typing import Tuple

import torch
from torch import Tensor
from torch.utils.data import Dataset


class CopyTaskDataset(Dataset):
    """
    Генерирует пары (x, y):

        x = noise_prefix + [COPY_ID] + payload + PAD
        y = payload + PAD

    Общая длина всегда равна seq_len.
    """

    def __init__(
        self,
        cnt: int,
        copy_id: int,
        pad_id: int,
        seq_len: int,
        vocab_low: int = 0,
        vocab_high: int = 9,
        seed: int | None = None,
    ) -> None:
        self.cnt = int(cnt)
        self.copy_id = int(copy_id)
        self.pad_id = int(pad_id)
        self.seq_len = int(seq_len)

        self.vocab_low = int(vocab_low)
        self.vocab_high = int(vocab_high)

        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return self.cnt

    def _rand_token(self) -> int:
        return self._rng.randint(self.vocab_low, self.vocab_high)

    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
        # COPY позиция случайная, но не последняя
        copy_pos = self._rng.randint(1, self.seq_len - 2)

        # payload занимает всё после COPY
        payload_len = self.seq_len - copy_pos - 1

        noise = [self._rand_token() for _ in range(copy_pos)]
        payload = [self._rand_token() for _ in range(payload_len)]

        input_seq = noise + [self.copy_id] + payload
        target_seq = payload + [self.pad_id] * (self.seq_len - payload_len)

        return (
            torch.tensor(input_seq, dtype=torch.long),
            torch.tensor(target_seq, dtype=torch.long),
        )
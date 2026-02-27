from torch import nn


class TestTransformerModel(nn.Module):
    def __init__(self, input_seq_len: int, vocab_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_seq_len, 32),
            nn.ReLU(),
            nn.Linear(32, vocab_size)
        )

    def forward(self, x):
        return self.net(x)
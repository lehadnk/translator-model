import torch
from torch import nn
from torch.utils.data import DataLoader

from translator_model.mytests.copy_bench.const import COPY_ID, PAD_ID, VOCAB_SIZE
from translator_model.mytests.copy_bench.dataset import CopyTaskDataset
from translator_model.mytests.copy_bench.model import Encoder, MultiHeadAttention, Transformer
from translator_model.mytests.copy_bench.positional_encoders import RotaryPositionalEncoder, SinusoidalPositionalEncoder

d_len = 32
seq_len = 128
batch_size = 128
encoder_blocks = 6
head_cnt = 8
steps = 100
lr=1e-3

dataset = CopyTaskDataset(
    cnt=1000,
    copy_id=COPY_ID,
    pad_id=PAD_ID,
    seq_len=seq_len,
)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

spe = SinusoidalPositionalEncoder(0, d_len, seq_len)
rpe = RotaryPositionalEncoder(d_len, seq_len)
pe = spe

encoders = []
for i in range(encoder_blocks):
    mha = MultiHeadAttention(pe, 0, d_len, head_cnt)
    encoders.append(Encoder(mha, d_len))

transformer = Transformer(pe, encoders, d_len)

criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
optimizer = torch.optim.Adam(transformer.parameters(), lr=lr)

for step in range(steps):
    transformer.train()

    batch = next(iter(loader))
    x, y = batch  # x: (B, S), y: (B, S)

    optimizer.zero_grad()

    logits = transformer(x)  # (B, S, VOCAB_SIZE)

    loss = criterion(
        logits.view(-1, VOCAB_SIZE),
        y.view(-1),
    )

    loss.backward()
    torch.nn.utils.clip_grad_norm_(transformer.parameters(), max_norm=1.0)
    optimizer.step()

    if step % 10 == 0:
        print(f"Loss: {loss.item()}")
import torch
from torch import nn
from torch.utils.data import DataLoader

from translator_model.mytests.copy_bench.const import COPY_ID, PAD_ID, VOCAB_SIZE
from translator_model.mytests.copy_bench.dataset import CopyTaskDataset
from translator_model.mytests.copy_bench.model import Encoder, MultiHeadAttention, Transformer
from translator_model.mytests.copy_bench.positional_encoders import (
    RotaryPositionalEncoder,
    SinusoidalPositionalEncoder,
)

device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# SETTINGS
# -----------------------------
d_len = 64
seq_len_train = 128
seq_len_test = 512
batch_size = 128
encoder_blocks = 6
head_cnt = 8
steps = 100
lr = 1e-3

# -----------------------------
# DATA
# -----------------------------
train_dataset = CopyTaskDataset(
    cnt=5000,
    copy_id=COPY_ID,
    pad_id=PAD_ID,
    seq_len=seq_len_train,
)

test_dataset = CopyTaskDataset(
    cnt=1000,
    copy_id=COPY_ID,
    pad_id=PAD_ID,
    seq_len=seq_len_test,
)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

# -----------------------------
# POSITIONAL ENCODERS
# -----------------------------
max_len = seq_len_test  # важный момент

spe = SinusoidalPositionalEncoder(0, d_len, max_len).to(device)
rpe = RotaryPositionalEncoder(d_len, max_len).to(device)

pe = rpe  # <-- меняй тут на rpe

# -----------------------------
# MODEL
# -----------------------------
encoders = []
for _ in range(encoder_blocks):
    mha = MultiHeadAttention(pe, 0, d_len, head_cnt)
    encoders.append(Encoder(mha, d_len))

model = Transformer(pe, encoders, d_len).to(device)

criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

# -----------------------------
# TRAIN
# -----------------------------
for step in range(steps):
    model.train()

    x, y = next(iter(train_loader))
    x, y = x.to(device), y.to(device)

    optimizer.zero_grad()
    logits = model(x)

    loss = criterion(
        logits.view(-1, VOCAB_SIZE),
        y.view(-1),
    )

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % 10 == 0:
        print(f"Train step {step}: {loss.item():.4f}")

# -----------------------------
# TEST ON LONGER SEQUENCE
# -----------------------------
model.eval()
total_loss = 0
count = 0

with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)

        logits = model(x)

        loss = criterion(
            logits.view(-1, VOCAB_SIZE),
            y.view(-1),
        )

        total_loss += loss.item()
        count += 1

print("Test loss on long sequence:", total_loss / count)
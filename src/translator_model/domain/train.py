import os.path
from pathlib import Path
from typing import List, Dict, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader

from translator_model.adapter.iterators import BaseProgress
from translator_model.domain.dataset import StreamingTranslationDataset, DatasetItem
from translator_model.domain.model import TransformerTranslator


def collate_fn(batch: List[DatasetItem]) -> Dict[str, torch.Tensor | list]:
    return {
        "encoder_in": torch.stack([item.encoder_in for item in batch]),
        "encoder_mask": torch.stack([item.encoder_mask for item in batch]),
        "decoder_in": torch.stack([item.decoder_in for item in batch]),
        "decoder_mask": torch.stack([item.decoder_mask for item in batch]),
        "label": torch.stack([item.label for item in batch]),
        "src_text": [item.src_text for item in batch],
        "out_text": [item.out_text for item in batch],
    }


def train_model(
    model: TransformerTranslator,
    dataset: StreamingTranslationDataset,
    progress: BaseProgress,
    lr: float,
    device: str,
    end_epoch: int,
    batch_size: int,
):
    device = torch.device(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-9)
    loss_fn = nn.CrossEntropyLoss(
        ignore_index=dataset.tokenizer.pad_id, label_smoothing=0.1
    ).to(device)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collate_fn,
        num_workers=0,
    )

    start_epoch = 0
    for epoch in range(start_epoch, end_epoch):
        torch.cuda.empty_cache()
        model.train()

        iterator = progress.start_epoch(epoch, dataloader)
        for batch in iterator:
            encoder_input = batch["encoder_in"].to(device)  # (b, seq)
            decoder_input = batch["decoder_in"].to(device)  # (B, seq)
            encoder_mask = batch["encoder_mask"].to(device)  # (B, 1, 1, seq)
            decoder_mask = batch["decoder_mask"].to(device)  # (B, 1, seq, seq)

            encoder_output = model.encode(
                encoder_input, encoder_mask
            )  # (B, seq, d_model)
            decoder_output = model.decode(
                encoder_output, encoder_mask, decoder_input, decoder_mask
            )  # (B, seq, d_model)
            proj_output = model.project(decoder_output)  # (B, seq, vocab_size)

            label = batch["label"].to(device)  # (B, seq)

            loss = loss_fn(
                proj_output.view(-1, dataset.tokenizer.vocab_size()), label.view(-1)
            )
            progress.update(loss=loss.item())

            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)


def save_model(model: TransformerTranslator, path: str | Path, epoch: int):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {"model_state_dict": model.state_dict(), "epoch": epoch},
        path,
    )


def load_model(
    model: TransformerTranslator, path: str | Path, device: str | torch.device = "cpu"
) -> Tuple[TransformerTranslator | None, int | None]:
    if not os.path.isfile(path):
        return None, None

    checkpoint = torch.load(path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, checkpoint["epoch"]

import torch


def pad_to_len(token_ids: torch.Tensor, src_seq: int, pad_id: int):
    # token_ids: [L] long tensor
    token_ids = token_ids.to(dtype=torch.long).view(-1)
    L = token_ids.numel()

    if L >= src_seq:
        x = token_ids[:src_seq]
    else:
        pad = torch.full(
            (src_seq - L,), pad_id, dtype=torch.long, device=token_ids.device
        )
        x = torch.cat([token_ids, pad], dim=0)

    src_mask = x != pad_id  # [src_seq], bool
    return x, src_mask

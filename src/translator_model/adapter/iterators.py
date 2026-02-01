from abc import ABC

from tqdm import tqdm


class BaseProgress(ABC):
    def start_epoch(self, epoch: int, dataloader): ...

    def update(self, loss: float): ...

    def end_epoch(self): ...


class TqdmProgress(BaseProgress):
    def __init__(self, batch_size: int, total: int):
        self.pbar = None
        self.batch_size = batch_size
        self.total = total

    def start_epoch(self, epoch: int, dataloader):
        self.pbar = tqdm(
            dataloader,
            desc=f"Processing Epoch {epoch:02d}",
            leave=True,
            total=self.total,
            unit_scale=self.batch_size,
            unit="sentences",
        )
        return self.pbar

    def update(self, loss: float):
        if self.pbar is not None:
            self.pbar.set_postfix({"loss": f"{loss:6.3f}"})

    def end_epoch(self):
        if self.pbar is not None:
            self.pbar.close()
            self.pbar = None


class NoOpProgress(BaseProgress):
    def __init__(self):
        self.loss = None

    def start_epoch(self, epoch: int, dataloader):
        return dataloader

    def update(self, loss: float):
        self.loss = loss

    def end_epoch(self):
        pass

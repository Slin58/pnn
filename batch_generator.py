from typing import List, Tuple, Generator, Generic
import numpy as np
import numpy.typing as npt
from mnist_dataset import MNISTDataset

class BatchGenerator[T]():
    """
    Erzeugt Batches für mehrere Epochen bis max_epochs.
    """
    def __init__(
        self,
        dataset: MNISTDataset,
        batch_size: int = 32,
        shuffle: bool = True,
        max_epochs: int = 1
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.max_epochs = max_epochs

    def __iter__(self) -> Generator[Tuple[int, List[npt.NDArray], List[npt.NDArray]], None, None]:
        indices = np.arange(self.dataset.num_samples)
        for epoch in range(1, self.max_epochs + 1):
            if self.shuffle:
                np.random.shuffle(indices)
            for start in range(0, self.dataset.num_samples, self.batch_size):
                batch_idx = indices[start: start + self.batch_size]
                batch_data = [self.dataset.data[i] for i in batch_idx]
                batch_labels = [self.dataset.labels[i] for i in batch_idx]
                yield epoch, batch_data, batch_labels

    def __len__(self) -> int:
        """Anzahl der Batches pro Epoche."""
        per_epoch = (self.dataset.num_samples + self.batch_size - 1) // self.batch_size
        return per_epoch * self.max_epochs
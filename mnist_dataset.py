from typing import List, Tuple
import numpy as np
from sklearn.datasets import fetch_openml

class MNISTDataset:
    """
    Lädt und speichert MNIST-Daten.
    """
    def __init__(self):
        self.data, self.labels = self._fetch_data()
        self.num_samples = len(self.data)

    def _fetch_data(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        # MNIST: 70 000 Samples
        mnist = fetch_openml("mnist_784", version=1, as_frame=False)
        target = mnist.target.astype(int)
        # One-hot Encoding
        y = np.zeros((target.size, 10), dtype=np.float32)
        y[np.arange(target.size), target] = 1
        data = [x for x in mnist.data]
        labels = [y_vec for y_vec in y]
        return data, labels


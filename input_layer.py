from layer_interface import LayerInterface
from tensor import Tensor, Shape
from sklearn.datasets import fetch_openml
import numpy as np

from typing import List


class InputLayer[T](LayerInterface):
    def __init__(self):
        super().__init__()

    def forward[T](self, data: List[np.ndarray]) -> List[Tensor]:

        data = [Tensor(a) for a in data]

        return data
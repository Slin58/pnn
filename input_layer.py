from layer_interface import LayerInterface
from tensor import Tensor, Shape
from sklearn.datasets import fetch_openml
import numpy as np

from typing import List


class InputLayer[T](LayerInterface):
    def __init__(self):
        super().__init__()

    def forward[T](self) -> Tensor:
        # name "mnist_784" corresponds to the 70 000-sample MNIST set
        mnist = fetch_openml("mnist_784", version=1, as_frame=False)

    
        target = mnist.target.astype(int)

        # Convert the labels to one-hot encoding
        # One-hot encode the labels
        y = np.zeros((target.size, 10))
        y[np.arange(target.size), target] = 1

        data = [Tensor(a) for a in mnist.data]
        labels = [Tensor(a) for a in y]

        return data, labels
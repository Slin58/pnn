from layer_interface import LayerInterface
from tensor import Tensor, Shape
from sklearn.datasets import fetch_openml
import numpy as np

from typing import List


class InputLayer[T](LayerInterface):
    def __init__(self):
        super().__init__()

    def forward[T](self) -> List[Tensor]:
        # name "mnist_784" corresponds to the 70 000-sample MNIST set
        mnist = fetch_openml("mnist_784", version=1, as_frame=False)


        labels = mnist.target.astype(int)

        # Convert the labels to one-hot encoding
        # One-hot encode the labels
        y = np.zeros((labels.size, 10))
        y[np.arange(labels.size), labels] = 1

        tensor_data = [Tensor(a) for a in mnist.data]
        tensor_labels = [Tensor(a) for a in y]


        return tensor_data, tensor_labels
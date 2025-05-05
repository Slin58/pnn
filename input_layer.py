from layer_interface import LayerInterface
from tensor import Tensor, Shape
from sklearn.datasets import load_digits


class InputLayer[T](LayerInterface):
    def __init__(self):
        super().__init__()

    def forward[T](self, in_tensor: [T]) -> Tensor:
        digits = load_digits()
        tensor = Tensor(elements_x=digits.data, elements_y=digits.target, shape=Shape(axis=[28, 28]), deltas=[])
        return tensor

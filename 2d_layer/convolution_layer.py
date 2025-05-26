import numpy as np

from layer.layer_interface import LayerInterface
from tensor import Shape, Tensor


class FullyConnectedLayer(LayerInterface):

    # in_shape = Shape((4, 3, 2)), out_shape = Shape((3, 2, 2)), kernel_size = Shape((2, 2)), num_filters = 2
    def __init__(self, in_shape: Shape, out_shape: Shape, kernel_size: Shape, num_filters: int):  # in/out_shape: Höhe, Breite, Kanäle
        super().__init__()
        self.in_shape = in_shape
        self.out_shape = out_shape
        self.kernel_size = kernel_size
        self.num_filters = num_filters

        self.weights = Tensor(
            elements=np.random.uniform(low=-0.5, high=0.5, size=(in_shape.axis[0], out_shape.axis[0])))
        self.bias = Tensor(elements=np.random.uniform(low=-0.5, high=0.5, size=(out_shape.axis[0],)))

    def forward(self, in_tensors: list[Tensor], out_tensors: list[Tensor]):
        """
        Forward Convolution:

        1. Filter durchlaufen und für jeden Filter Convolution auf jeden Kanal anwenden.
        2. Ergebnis Summe aller Kanäle in Filter 1 ist Output1 und dasselbe für die anderen
        3. Auf jeden output den jeweiligen Bias
        """
        pass

    def backward(self, out_tensors: list[Tensor], in_tensors: list[Tensor]):
        pass

    def calculate_delta_weights(self, out_tensors: list[Tensor], in_tensors: list[Tensor]):
        pass

    def save_params(self, path):
        pass

    def load_params(self, path):
        pass

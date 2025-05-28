import numpy as np

from layer.layer_interface import LayerInterface
from tensor import Shape, Tensor


class Conv2DLayer(LayerInterface):

    # in_shape = Shape((4, 3, 2)), out_shape = Shape((3, 2, 2)), kernel_size = Shape((2, 2)), num_filters = 2
    def __init__(self, in_shape: Shape, out_shape: Shape, kernel_size: Shape, num_filters: int, stride=(1, 1)):  # in/out_shape: Höhe, Breite, Kanäle -> Filter entsprechen den Outputkanälen
        super().__init__()
        if (out_shape.axis[0] != (in_shape.axis[0] - kernel_size.axis[0]) / stride[0] + 1
                or out_shape.axis[1] != (in_shape.axis[1] - kernel_size.axis[1]) / stride[1] + 1):
            raise ValueError('out_shape must be (in_shape - kernel) / stride + 1)')

        self.in_shape = in_shape
        self.out_shape = out_shape
        self.kernel_size = kernel_size
        self.num_filters = num_filters
        self.stride = stride

        self.weights = Tensor(elements=np.random.uniform(low=-0.5, high=0.5, size=(
            kernel_size.axis[0], kernel_size.axis[1], in_shape.axis[2], num_filters)))
        self.bias = Tensor(elements=np.random.uniform(low=-0.5, high=0.5, size=num_filters))

    def forward(self, in_tensors: list[Tensor], out_tensors: list[Tensor]):
        print(out_tensors[0].shape.axis)
        for in_tensor, out_tensor in zip(in_tensors, out_tensors):
            for pos_x in range(0, in_tensor.shape.axis[0]-self.kernel_size.axis[0]+1, self.stride[0]):  # Durchlauf durchs Bild in X-Richtung
                for pos_y in range(0, in_tensor.shape.axis[1]-self.kernel_size.axis[1]+1, self.stride[1]):  # Durchlauf durchs Bild in Y-Richtung
                    for f in range(self.num_filters):   # out_channels / Filter
                        print("num_filter:", self.num_filters)
                        print("f:", f)
                        print("pos_x", pos_x)
                        print("pos_y", pos_y)

                        out_tensor.elements[int(pos_x / self.stride[0])][int(pos_y / self.stride[1])][f] = self.bias.elements[f]
                        for k in range(in_tensor.shape.axis[2]):    # in_channels
                            for i in range(self.kernel_size.axis[0]):   # Durchlauf in i des Filters + Bild
                                for j in range(self.kernel_size.axis[1]):   # Durchlauf in j des Filters + Bild
                                    out_tensor.elements[int(pos_x/self.stride[0])][int(pos_y/self.stride[1])][f] \
                                        += in_tensor.elements[pos_x+i][pos_y+j][k] * self.weights.elements[i][j][k][f]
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

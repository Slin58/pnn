from layer_interface import LayerInterface
from tensor import Tensor, Shape
from typing import List
import numpy as np


class FullyConnectedLayer(LayerInterface):

    def __init__(self, in_shape: Shape, out_shape: Shape):
        super().__init__()

        self.in_shape = in_shape
        self.out_shape = out_shape
        self.weights = Tensor(elements=np.random.uniform(low=-0.5, high=0.5, size=(in_shape.axis[0], out_shape.axis[0])))
        self.bias = Tensor(elements=np.random.uniform(low=-0.5, high=0.5, size=(out_shape.axis[0],)))

    def forward(self, in_tensors: List[Tensor], out_tensors: List[Tensor]) -> List[Tensor]:
        for x in range(len(in_tensors)):
            # out_tensor[x].elements = out_tensor[x].shape.axis[0]
            print(f"Range out_tensor {range(in_tensors[x].shape.axis[0])}")

            for i in range(out_tensors[x].shape.axis[0]):
                result = 0
                for j in range(in_tensors[x].shape.axis[0]):
                    print("i: ", i)
                    print("j: ", j)
                    print("Weight Shape", self.weights.elements.shape)
                    result += in_tensors[x].elements[j] * self.weights.elements[j][i]
                result += self.bias.elements[i]
                out_tensors[x].elements[i] = result

        return out_tensors

    def backward(self, out_tensors: List[Tensor], in_tensors: List[Tensor]) -> List[Tensor]:
        for x in range(len(out_tensors)):
            for j in range(in_tensors[x].shape.axis[0]):
                delta_sum = 0
                for i in range(out_tensors[x].shape.axis[0]):
                    delta_sum += out_tensors[x].deltas[i] * self.weights.elements[j][i]

                in_tensors[x].deltas[j] = delta_sum
        return in_tensors

    def calculate_delta_weights(self, out_tensors: List[Tensor], in_tensors: List[Tensor]):
        for x in range(len(out_tensors)):
            for i in range(out_tensors[x].shape.axis[0]):
                self.bias.deltas[i] += out_tensors[x].deltas[i]
                for j in range(in_tensors[x].shape.axis[0]):
                    self.weights.deltas[j][i] += out_tensors[x].deltas[i] * in_tensors[x].elements[j]
        self.weights.deltas /= len(out_tensors)
        self.bias.deltas /= len(out_tensors)

    def initialize_weights_bias(self, weights: Tensor, bias: Tensor):
        self.weights = weights
        self.bias = bias

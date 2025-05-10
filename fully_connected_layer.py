from layer_interface import LayerInterface
from tensor import Tensor, Shape
from typing import List
import numpy as np


class FullyConnectedLayer(LayerInterface):

    def __init__(self, amount_nodes_in: int, amount_nodes_out: int):
        super().__init__()

        self.amount_nodes_in = amount_nodes_in
        self.amount_nodes_out = amount_nodes_out
        self.weight_matrix = Tensor(elements=np.zeros((amount_nodes_out, amount_nodes_in)))
        self.bias_matrix = Tensor(elements=np.zeros(amount_nodes_out))

    # def __init__(self, weight_matrix: Tensor, biases: Tensor):
    #    super().__init__()
    #    self.weight_matrix = weight_matrix
    #    self.biases = biases

    def forward(self, in_tensors: List[Tensor], out_tensors: List[Tensor]) -> List[Tensor]:

        for x in range(len(in_tensors)):
            # out_tensor[x].elements = out_tensor[x].shape.axis[0]
            for i in range(out_tensors[x].shape.axis[0]):
                result = 0
                for j in range(in_tensors[x].shape.axis[0]):
                    result += in_tensors[x].elements[j] * self.weight_matrix.elements[i][j]
                result += self.bias_matrix.elements[i]
                out_tensors[x].elements[i] = result

        return out_tensors

    def backward(self, out_tensors: List[Tensor], in_tensors: List[Tensor]) -> List[Tensor]:
        for x in range(len(out_tensors)):
            for j in range(in_tensors[x].shape.axis[0]):
                delta_sum = 0
                for i in range(out_tensors[x].shape.axis[0]):
                    delta_sum += out_tensors[x].deltas[i] * self.weight_matrix.elements[i][j]

                in_tensors[x].deltas[j] = delta_sum
        return in_tensors

    def calculate_delta_weights(self, out_tensors: List[Tensor], in_tensors: List[Tensor]):
        for x in range(len(out_tensors)):
            for i in range(out_tensors[x].shape.axis[0]):
                self.bias_matrix.deltas[i] += out_tensors[x].deltas[i]
                for j in range(in_tensors[x].shape.axis[0]):
                    self.weight_matrix.deltas[i][j] += out_tensors[x].deltas[i] * in_tensors[x].elements[j]
        self.weight_matrix.deltas /= len(out_tensors)
        self.bias_matrix.deltas /= len(out_tensors)

    def initialize_weights_bias(self, weights: Tensor, bias: Tensor):
        self.weight_matrix = weights
        self.bias_matrix = bias

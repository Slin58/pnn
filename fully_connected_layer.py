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

    def forward(self, in_tensors: List[Tensor], out_tensor: List[Tensor]) -> List[Tensor]:

        for x in range(len(in_tensors)):
            # out_tensor[x].elements = out_tensor[x].shape.axis[0]
            for i in range(out_tensor[0].shape.axis[0]):
                result = 0
                for j in range(in_tensors[x].shape.axis[0]):
                    result += in_tensors[x].elements[j] * self.weight_matrix.elements[i][j]
                result += self.bias_matrix.elements[i]
                out_tensor[x].elements[i] = result

        return out_tensor

    def backward(self, out_tensors: List[Tensor], in_tensors: List[Tensor]):
        pass  # todo

    def calculate_delta_weights(self, out_tensors: List[Tensor], in_tensors: List[Tensor]):
        pass  # todo

    def initialize_weights_bias(self, weights: Tensor, bias: Tensor):
        self.weight_matrix = weights
        self.bias_matrix = bias

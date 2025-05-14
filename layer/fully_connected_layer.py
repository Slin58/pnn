from layer.layer_interface import LayerInterface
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

    def forward(self, in_tensors: List[Tensor], out_tensors: List[Tensor]):
        weights = np.array(self.weights.elements)
        bias = np.array(self.bias.elements)

        for input_tensor, output_tensor in zip(in_tensors, out_tensors):
            input_vec = np.array(input_tensor.elements)
            output_tensor.elements[:] = input_vec @ weights + bias

    def backward(self, out_tensors: List[Tensor], in_tensors: List[Tensor]):
        weights = np.array(self.weights.elements)

        for output_tensor, input_tensor in zip(out_tensors, in_tensors):
            out_deltas = np.array(output_tensor.deltas)
            input_tensor.deltas[:] = weights @ out_deltas

    def calculate_delta_weights(self, out_tensors: List[Tensor], in_tensors: List[Tensor]):
        input_dim = len(in_tensors[0].elements)
        output_dim = len(out_tensors[0].deltas)

        # Initialize delta accumulators
        weight_deltas = np.zeros((input_dim, output_dim))
        bias_deltas = np.zeros(output_dim)

        for input_tensor, output_tensor in zip(in_tensors, out_tensors):
            input_vec = np.array(input_tensor.elements)
            output_deltas = np.array(output_tensor.deltas)

            # Outer product for weight deltas
            weight_deltas += np.outer(input_vec, output_deltas)
            bias_deltas += output_deltas

        # Normalize by batch size
        batch_size = len(out_tensors)
        self.weights.deltas[:] = (weight_deltas / batch_size).tolist()
        self.bias.deltas[:] = (bias_deltas / batch_size).tolist()

    def initialize_weights_bias(self, weights: Tensor, bias: Tensor):
        self.weights = weights
        self.bias = bias

    def forward_old(self, in_tensors: List[Tensor], out_tensors: List[Tensor]):
        for x in range(len(in_tensors)):
            for i in range(out_tensors[x].shape.axis[0]):
                result = 0
                for j in range(in_tensors[x].shape.axis[0]):
                    result += in_tensors[x].elements[j] * self.weights.elements[j][i]
                result += self.bias.elements[i]
                out_tensors[x].elements[i] = result

    def backward_old(self, out_tensors: List[Tensor], in_tensors: List[Tensor]):
        for x in range(len(out_tensors)):
            for i in range(in_tensors[x].shape.axis[0]):
                delta_sum = 0
                for j in range(out_tensors[x].shape.axis[0]):
                    delta_sum += out_tensors[x].deltas[j] * self.weights.elements[i][j]

                in_tensors[x].deltas[i] = delta_sum

    def calculate_delta_weights_old(self, out_tensors: List[Tensor], in_tensors: List[Tensor]):
        for x in range(len(out_tensors)):
            for i in range(out_tensors[x].shape.axis[0]):
                self.bias.deltas[i] += out_tensors[x].deltas[i]
                for j in range(in_tensors[x].shape.axis[0]):
                    self.weights.deltas[j][i] = out_tensors[x].deltas[i] * in_tensors[x].elements[j]
        self.weights.deltas /= len(out_tensors)
        self.bias.deltas /= len(out_tensors)

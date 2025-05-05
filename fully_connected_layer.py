from layer_interface import LayerInterface
from tensor import Tensor
from tensor import Shape


class FullyConnectedLayer(LayerInterface):
    def __init__(self, weight_matrix: Tensor, biases: Tensor):
        super().__init__()
        self.weight_matrix = weight_matrix
        self.biases = biases

    def forward(self, in_tensors: [Tensor], out_tensor: [Tensor]) -> Tensor:

        for x in range (len(in_tensors) - 1):
            #out_tensor[x].elements = out_tensor[x].shape.axis[0]
            for i in range(0, out_tensor[0].shape.axis[0] - 1):
                result = 0
                for j in range(0,in_tensors[x].shape.axis[0] - 1):
                    print(in_tensors[i])
                    print(in_tensors[i].elements[j])
                    result += (in_tensors[i].elements[j] * self.weight_matrix[j][i])
                result = self.biases[i]
                out_tensor[x].elements[i] = result

        return out_tensor

    def backward(self, out_tensors: [Tensor], in_tensors: [Tensor]):
        pass  # todo

    def calculate_delta_weights(self, out_tensors: [Tensor], in_tensors: [Tensor]):
        pass  # todo

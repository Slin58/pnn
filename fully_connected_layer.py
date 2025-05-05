from layer_interface import LayerInterface
from tensor import Tensor
from tensor import Shape


class FullyConnectedLayer(LayerInterface):
    def __init__(self, weight_matrix: Tensor, biases: Tensor):
        super().__init__()
        self.weight_matrix = weight_matrix
        self.biases = biases

    def forward(self, in_tensors: [Tensor], out_tensor: [Tensor]) -> Tensor:

        for x in range (len(in_tensors)):
            #out_tensor[x].elements = out_tensor[x].shape.axis[0]
            for i in range(out_tensor[0].shape.axis[0]):
                print("i:", i)
                result = 0
                for j in range(in_tensors[x].shape.axis[0]):
                    print("j:", j)
                    result += in_tensors[x].elements[j] * self.weight_matrix[i][j]
                result += self.biases[i]
                out_tensor[x].elements[i] = result

        return out_tensor

    def backward(self, out_tensors: [Tensor], in_tensors: [Tensor]):
        pass  # todo

    def calculate_delta_weights(self, out_tensors: [Tensor], in_tensors: [Tensor]):
        pass  # todo

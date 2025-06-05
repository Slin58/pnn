from layer import layer_interface
from tensor import Tensor


class Flatten(layer_interface):
    def __init__(self):
        pass

    def forward(self, in_tensors: list[Tensor], out_tensors: list[Tensor]):
        for in_tensor, out_tensor in zip(in_tensors, out_tensors):
            out_tensor = Tensor(in_tensor.reshape(in_tensor.shape[0]*in_tensor.shape[1], 1))

    def backward(self, out_tensors: list[Tensor], in_tensors: list[Tensor]):
        pass

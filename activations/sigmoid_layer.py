from layer_interface import LayerInterface
import numpy as np
from tensor import Tensor, Shape
from typing import List


class ActivationsSigmoidLayer(LayerInterface):

    def forward(self, in_tensors: List[Tensor], out_tensors: List[Tensor]) -> Tensor:
        """
        Forward-Pass:
        y = sigmoid(x) = 1 / (1 + exp(-x))
        """
        for in_tensor, out_tensor in zip(in_tensors, out_tensors):

            # Sigmoid anwenden:out_tensor =  sigmoid(x) = 1 / (1 + exp(-x))

            out_tensor.elements = 1.0 / (1.0 + np.exp(-in_tensor.elements))


        return out_tensors
            

    def backward(self, out_tensors: List[Tensor], in_tensors: List[Tensor]):
        """
        Backward-Pass:
        δX = δY ⊙ sigmoid(x) ⊙ (1 - sigmoid(x))
        """


        for in_tensor, out_tensor in zip(in_tensors, out_tensors):

            delta_y = out_tensor.deltas

            # Ableitung der Sigmoid-Funktion
            sig_grad = out_tensor.elements* (1.0 - out_tensor.elements)

            # Elementweise Multiplikation
            delta_x = delta_y * sig_grad

            # ins in_tensors schreiben
            in_tensor.deltas = delta_x
        return in_tensors

   
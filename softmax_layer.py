from layer_interface import LayerInterface
import numpy as np
from tensor import Tensor, Shape
from typing import List

class SoftmaxOutputLayer(LayerInterface):

    def __init__(self, in_shape: Shape, out_shape: Shape):
        super().__init__()
        self.in_shape = in_shape
        self.out_shape = out_shape


    def forward(self, in_tensors: List[Tensor], out_tensors: List[Tensor]) -> List[Tensor]:
        """
        Forward-Pass:
          y_i = exp(x_i) / sum_j exp(x_j)
        numerisch stabilisiert durch Subtraktion des Max-Werts pro Zeile.
        """

        for in_tensor, out_tensor in zip(in_tensors, out_tensors):
            # Softmax anwenden: y_i = exp(x_i) / sum_j exp(x_j)
            # numerisch stabilisiert durch Subtraktion des Max-Werts pro Zeile.
            
            # Ziehe zeilenweise das Maximum ab, um Overflows bei exp(x) zu verhindern.
            x_shift = in_tensor.elements - np.max(in_tensor.elements, axis=-1, keepdims=True) 
            exp_x   = np.exp(x_shift) # wendet e hoch x auf jedes element an
            out_tensor.elements = exp_x / np.sum(exp_x, axis=-1, keepdims=True) # Normalisierung

            print(f"Softmax: {out_tensor.elements}")

        return out_tensors


    def backward(self, out_tensors: List[Tensor], in_tensors: List[Tensor]):
        """
        Backward-Pass über die Softmax-Jacobian:
          δX[k] = J[k] @ δY[k]  für jede Sample-Zeile k
          J = diag(y) - y y^T
        """

        for in_tensor, out_tensor in zip(in_tensors, out_tensors):
            
            delta_y = out_tensor.deltas
            y = out_tensor.elements

            # Berechnung der Jacobian-Matrix
            # J = diag(y) - y y^T
            # y ist hier die Ausgabe der Softmax-Funktion
            # delta_y ist der Fehler vom nächsten Layer
            diag_y = np.diag(y.flatten())
            y_outer = np.outer(y, y)
            J = diag_y - y_outer
            # Berechnung des Gradienten
            delta_x = np.dot(J, delta_y.T).T
            # ins in_tensors schreiben
            in_tensor.deltas = delta_x
        return in_tensors
      
  
from typing import List
import numpy as np
import numpy.typing as npt


class Shape:  # Shape with axis: [3,3] refers to a matrix with 3 rows and 3 columns
    def __init__(self, axis: List[int]):
        self.axis = axis
        # /volume # Int


class Tensor:
    def __init__(self, elements: npt.NDArray[np.float64]):
        self.elements = elements  # data of tensor
        self.shape = Shape(axis=elements.shape)
        self.deltas = np.empty_like(elements)  # deltas for backpropagation

    
    @classmethod
    def empty_like(cls, tensor: 'Tensor'):
        return cls(np.empty_like(tensor.elements))

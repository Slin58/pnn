class Shape:  # Shape with axis: [3,3] refers to a matrix with 3 rows and 3 columns
    def __init__(self, axis: [int]):
        self.axis = axis
        # /volume # Int


class Tensor:
    def __init__(self, elements: [float], shape: Shape, deltas: [float]):
        self.elements = elements  # data of tensor
        self.shape = shape  # shape says how elements are formatted: Shape (axis = [3, 3] -> [[0,0,0],[0,0,0],[0,0,0]]
        self.deltas = deltas  # calculated deltas after every backward/training?? todo should be lazy

from tensor import Tensor
import math


class CrossEntropy:

    def __init__(self):
        pass

    def forward(seld, in_tensor: list[Tensor], labels: list[Tensor]) -> Tensor:
        """
        Formula:
        CrossEntropy = -Σ (t_i * log(x_i))
        """

        cross_entropy = []

        for i in range(len(in_tensor.elements)) and range(len(labels.elements)):
            result_per_sample = 0
            # inner_list = []
            for j in range(len(in_tensor.elements[i])) and range(len(labels.elements[i])):
                result_per_sample += labels.elements[i][j] * math.log(in_tensor.elements[i][j])

            cross_entropy.append([-result_per_sample])

        return Tensor(
            elements=cross_entropy,
            shape=None,
            deltas=None
        )

    def backward(self, in_tensor: list[Tensor], labels: list[Tensor]) -> Tensor:
        """
        Formula:
        CrossEntropy_backward = - t_i / x_i
        """

        back_prop_cross_entropy = []

        for i in range(len(in_tensor.elements)) and range(len(labels.elements)):
            res = 0
            inner_list = []
            for j in range(len(in_tensor.elements[i])) and range(len(labels.elements[i])):
                res = - (labels.elements[i][j] / in_tensor.elements[i][j])
                inner_list.append(res)

            back_prop_cross_entropy.append(inner_list)

        return Tensor(
            elements=back_prop_cross_entropy,
            shape=None,
            deltas=None
        )
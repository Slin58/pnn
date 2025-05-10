from tensor import Tensor

class MeanSquaredError:

    def __init__(self):
        pass

    def forward(self, in_tensor: list[Tensor], labels: list[Tensor]) -> Tensor:
        """
        Formula:
        MSE = (1/n) * Σ (x_i - t_i)^2
        """

        mse = []

        for i in range(len(in_tensor.elements)) and range(len(labels.elements)):
            n = len(in_tensor.elements[i])
            sum = 0
            for j in range(len(in_tensor.elements[i])) and range(len(labels.elements[i])):
                sum += (in_tensor.elements[i][j] - labels.elements[i][j]) ** 2

            mse.append([sum / n])

        return Tensor(
            elements=mse,
            shape=None,
            deltas=None
        )

    def backward(self, in_tensor: list[Tensor], labels: list[Tensor]) -> Tensor:
        """
        Formula:
        MSE_backward = (2/n) * (x_i - t_i)
        """

        mse_matrix = []
        for i in range(len(in_tensor.elements)) and range(len(labels.elements)):
            a = 2 / len(in_tensor.elements[i])
            inner_list = []
            for j in range(len(in_tensor.elements[i])) and range(len(labels.elements[i])):
                mse_backwards = a * (in_tensor.elements[i][j] - labels.elements[i][j])
                inner_list.append(mse_backwards)

            mse_matrix.append(inner_list)

        return Tensor(
            elements=mse_matrix,
            shape=None,
            deltas=None
        )
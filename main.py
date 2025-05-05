import json
import numpy
from keras.datasets import mnist


class Shape:  # Shape with axis: [3,3] refers to a matrix with 3 rows and 3 columns
    def __init__(self, axis: [int]):
        self.axis = axis
        # /volume # Int


class Tensor:
    def __init__(self, elements: [float], shape: Shape, deltas: [float]):
        self.elements = elements  # data of tensor
        self.shape = shape  # shape says how elements are formatted: Shape (axis = [3, 3] -> [[0,0,0],[0,0,0],[0,0,0]]
        self.deltas = deltas  # calculated deltas after every backward/training?? todo should be lazy


class LayerInterface:
    def __init__(self):
        pass

    def forward(self, in_tensors: [Tensor]) -> Tensor:
        pass  # todo

    def backward(self, out_tensors: [Tensor], in_tensors: [Tensor]):
        pass  # todo

    def calculate_delta_weights(self, out_tensors: [Tensor], in_tensors: [Tensor]):
        pass  # todo

    def save_params(self, folder_path):
        data = {"test": "test1"}
        with open(folder_path, "w") as file:
            json.dump(data, file)

    def load_params(self, folder_path):
        with open(folder_path, "r") as openfile:
            json_data = json.load(openfile)
            print(json_data)


class InputLayer[T](LayerInterface):
    def __init__(self):
        super().__init__()

    def forward[T](self, in_tensor: [T]) -> Tensor:
        for r in in_tensor:
            print("")

        tensor = Tensor(elements=[], shape=Shape(axis=[28, 28]), deltas=[])

        # todo transformiert die Eingabedaten in für das Netz lesbare Tensoren
        return tensor


class Network[T]:
    def __init__(self, input_layer: InputLayer[T], layers: [LayerInterface], delta_params: [], caches):
        self.input_layer = input_layer
        self.layers = layers
        self.delta_params = delta_params
        self.caches = caches

    def forward(self, rawdata):  # todo
        pass

    def backpropagation(self):  # todo
        pass

    def save_params(self, folder_path):
        # todo schleife durch gesamtes Netz und alle Weights speichern -> dafür save_params von Tensor nutzen
        data = {"parameter1": "value1"}
        with open(folder_path, "w") as file:
            json.dump(data, file)

    def load_params(self, folder_path):
        # todo schleife durch gesamtes Netz und alle Weights an die gespeicherten Daten anpassen
        #  -> dafür load_params von Tensor nutzen
        with open(folder_path, "r") as openfile:
            json_data = json.load(openfile)
            print(json_data)


class SGDTrainer:
    def __init__(self):
        pass

    def train(self, use_save_params: bool, intervals: int, learning_rate: float):  # learning_rate between 0 and 1
        # todo -> do forward, backward and calculate_weights for whole network
        pass


if __name__ == '__main__':
    input_layer1 = InputLayer[LayerInterface()]

    network = Network(input_layer=input_layer1, layers=[], delta_params=[], caches=None)
    network.save_params("sample.json")
    network.load_params("sample.json")

    # todo different Layers: Fully Connected Layers, Activation (Relu, Sigmoid, TanH), Softmax
    # todo loss function -> Cross-Entropy, Mean-Squared Error
    # todo Optimizer: Standard Stochastik Gradient Descent
    # todo Gewichtsinitialisierung: Zufällig zwischen [-0.5, 0,5] -> dafür gesamtes Netz durchlaufen

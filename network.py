from fully_connected_layer import FullyConnectedLayer
from input_layer import InputLayer
from layer_interface import LayerInterface
from tensor import Tensor, Shape
import json
import numpy as np
from typing import List


class Network[T]:
    def __init__(self, input_layer: InputLayer[T], layers: [LayerInterface], delta_params: [], caches):
        self.input_layer = input_layer
        self.layers = layers
        self.delta_params = delta_params
        self.caches = caches

    def forward(self, rawdata) -> List[Tensor]:
        data = self.input_layer.forward()
        for layer in self.layers:
            data = layer.forward(data)
        return data

    def backpropagation(self):  # todo go through all layers
        pass

    def initialize_params_random(self):
        for layer in self.layers:
            if isinstance(layer, FullyConnectedLayer):
                shape = layer.weight_matrix.shape
                layer.weight_matrix = Tensor(elements=np.random.rand(shape.axis[0],shape.axis[1]) - 0.5)

                shape = layer.bias_matrix.shape
                layer.bias_matrix = Tensor(elements=np.random.rand(shape.axis[0]) - 0.5)

    def save_params(self, folder_path):
        # todo schleife durch gesamtes Netz und alle Weights speichern -> dafür save_params von LayerInterface nutzen
        pass

    def load_params(self, folder_path):
        # todo schleife durch gesamtes Netz und alle Weights an die gespeicherten Daten anpassen
        #  -> dafür load_params von LayerInterface nutzen
        pass

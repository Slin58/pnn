from input_layer import InputLayer
from layer_interface import LayerInterface
import json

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
        pass

    def load_params(self, folder_path):
        # todo schleife durch gesamtes Netz und alle Weights an die gespeicherten Daten anpassen
        #  -> dafür load_params von Tensor nutzen
        ...
from input_layer import InputLayer
from layer_interface import LayerInterface
from tensor import Tensor
from typing import List
import json

class Network:
    def __init__(self, input_layer: InputLayer, layers: list[LayerInterface], delta_params: List[Tensor], caches):
        self.input_layer = input_layer
        self.layers = layers
        self.delta_params = delta_params
        self.caches = caches

  

    def forward(self):  # todo
        self.caches = []

        data = self.input_layer.forward(self.input_layer.in_tensors, self.input_layer.out_tensors)

        self.caches.append(data)

        for layer in self.layers:
            data = layer.forward(data, layer.out_tensors)
            self.caches.append(data)
        return data
    


    def backprop(self): 
        pass

        

    def get_weights(self):
        weights = []
        for layer in self.layers:
            if hasattr(layer, 'weight_matrix'):
                weights.append(layer.weight_matrix)
        return weights
    
    def get_biases(self):
        biases = []
        for layer in self.layers:
            if hasattr(layer, 'biases'):
                biases.append(layer.biases)
        return biases
    
    def get_params(self):
        return [(w, b) for w, b in zip(self.get_weights(), self.get_biases())]
    
    def get_deltas(self):
        deltas = []
        for layer in self.layers:
            if hasattr(layer, 'delta_weights'):
                deltas.append(layer.delta_weights)
        return deltas



    def save_params(self):
        # todo schleife durch gesamtes Netz und alle Weights speichern -> dafür save_params von Tensor nutzen
        pass

    def load_params(self):
        # todo schleife durch gesamtes Netz und alle Weights an die gespeicherten Daten anpassen
        #  -> dafür load_params von Tensor nutzen
        ...
from fully_connected_layer import FullyConnectedLayer
from input_layer import InputLayer
from layer_interface import LayerInterface
from tensor import Tensor
from typing import List
import numpy as np
from fully_connected_layer import FullyConnectedLayer

class Network:
    def __init__(self, input_layer: InputLayer, layers: list[LayerInterface], delta_params: List[Tensor], caches):
        self.input_layer = input_layer
        self.layers = layers
        self.delta_params = delta_params
        self.caches = caches

  

    def forward(self, data: List[np.ndarray]):  # todo
        self.caches = []

        in_tensors = self.input_layer.forward(data)
        out_tensors = [Tensor.empty_like(tensor) for tensor in in_tensors]

        for layer in self.layers:
            out_tensors = layer.forward(in_tensors, out_tensors)
            self.caches.append(out_tensors)

        return out_tensors

    def backprop(self): 

        out_tensors = self.caches[-1]
        in_tensors = self.caches[-2]

        for layer in reversed(self.layers):
            out_tensors = layer.backward(out_tensors, in_tensors)
            in_tensors = self.caches[self.layers.index(layer) - 1] if self.layers.index(layer) > 0 else None

        return 
        

    
    """
    def initialize_params_random(self):
        for layer in self.layers:
            if isinstance(layer, FullyConnectedLayer):
                shape = layer.weight_matrix.shape
                layer.weight_matrix = Tensor(elements=np.random.rand(shape.axis[0],shape.axis[1]) - 0.5)

                shape = layer.bias_matrix.shape
                layer.bias_matrix = Tensor(elements=np.random.rand(shape.axis[0]) - 0.5)

    """
 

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
    
    
    def get_delta_weights(self):
        delta_weights = []
        for layer in self.layers:
            if hasattr(layer, 'delta_weights'):
                delta_weights.append(layer.delta_weights)
        return delta_weights
    
    def get_delta_biases(self):
        delta_biases = []
        for layer in self.layers:
            if hasattr(layer, 'delta_biases'):
                delta_biases.append(layer.delta_biases)
        return delta_biases
    
    def get_deltas(self):
        return [(dw, db) for dw, db in zip(self.get_delta_weights(), self.get_delta_biases())]



    def save_params(self):
        # todo schleife durch gesamtes Netz und alle Weights speichern -> dafür save_params von Tensor nutzen
        pass

    def load_params(self):
        # todo schleife durch gesamtes Netz und alle Weights an die gespeicherten Daten anpassen
        #  -> dafür load_params von LayerInterface nutzen
        pass
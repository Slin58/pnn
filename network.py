from input_layer import InputLayer
from layer_interface import LayerInterface
from tensor import Tensor
from typing import List
import numpy as np
import numpy.typing as npt
from fully_connected_layer import FullyConnectedLayer

class Network:
    def __init__(self, input_layer: InputLayer, layers: list[LayerInterface], delta_params: List[Tensor]=[], caches:List[Tensor]=[]):
        self.input_layer = input_layer
        self.layers = layers
        self.delta_params = delta_params
        self.caches = caches

    def forward(self, data: List[np.ndarray]):
        self.caches = []

        in_tensors = self.input_layer.forward(data)

        for layer in self.layers:
            out_tensors = []
            for _ in in_tensors:
                out_tensors.append(Tensor(elements= np.zeros(layer.out_shape.axis[0], dtype=np.float64)))

            out_tensors = layer.forward(in_tensors, out_tensors)
            self.caches.append(out_tensors)
            in_tensors = out_tensors

        return out_tensors

    def backprop(self, in_tensors, out_tensors):

        #out_tensors = self.caches[-1]
        #in_tensors = self.caches[-2]

        for layer in reversed(self.layers):
            out_tensors = layer.backward(out_tensors, in_tensors)

            if isinstance(layer, FullyConnectedLayer):

                # Calculate delta weights and biases (function works for weights and biases)
                layer.calculate_delta_weights(out_tensors, in_tensors)
            #if self.layers.index(layer) > 0:
            #    in_tensors = self.caches[self.layers.index(layer) - 1]

    def get_fc_layers(self) -> List[FullyConnectedLayer]:
        fc_layers = []
        for layer in self.layers:
            if isinstance(layer, FullyConnectedLayer):
                fc_layers.append(layer)
        return fc_layers
        

    
    """
    def initialize_params_random(self):
        for layer in self.layers:
            if isinstance(layer, FullyConnectedLayer):
                shape = layer.weight_matrix.shape
                layer.weight_matrix = Tensor(elements=np.random.rand(shape.axis[0],shape.axis[1]) - 0.5)

                shape = layer.bias_matrix.shape
                layer.bias_matrix = Tensor(elements=np.random.rand(shape.axis[0]) - 0.5)

    """
 

    def get_weights(self) -> List[np.ndarray]:
        return [layer.weights.elements for layer in self.get_fc_layers()]
    
    def get_biases(self):
        return [layer.bias.elements for layer in self.get_fc_layers()]
    
    def get_params(self):
        return [(w, b) for w, b in zip(self.get_weights(), self.get_biases())]    
    
    def get_delta_weights(self):
        return [layer.weights.deltas for layer in self.get_fc_layers()]
    
    def get_delta_biases(self):
        return [layer.bias.deltas for layer in self.get_fc_layers()]
    
    def get_deltas(self):
        return [(dw, db) for dw, db in zip(self.get_delta_weights(), self.get_delta_biases())]


    def save_params(self):
        # todo schleife durch gesamtes Netz und alle Weights speichern -> dafür save_params von Tensor nutzen
        pass

    def load_params(self):
        # todo schleife durch gesamtes Netz und alle Weights an die gespeicherten Daten anpassen
        #  -> dafür load_params von LayerInterface nutzen
        pass
import json

from layer.input_layer import InputLayer
from layer.layer_interface import LayerInterface
from tensor import Tensor, Shape
from typing import List
import numpy as np
import numpy.typing as npt
from layer.fully_connected_layer import FullyConnectedLayer


class Network:
    def __init__(self, caches: List[List[Tensor]], input_layer: InputLayer, layers: list[LayerInterface],
                 delta_params: List[Tensor] = [],
                 ):
        self.input_layer = input_layer
        self.layers = layers
        self.delta_params = delta_params
        self.caches = caches

    def forward(self, data: List[npt.NDArray]):
        self.caches = []

        # Input Layer
        in_tensors = self.input_layer.forward(data)
        self.caches.append(in_tensors)
        for layer in self.layers:
            # initialize enough out_tensors for layer
            out_tensors = []
            for _ in in_tensors:
                if hasattr(layer, 'out_shape'):
                    out_tensors.append(Tensor(elements=np.zeros(layer.out_shape.axis[0], dtype=Tensor.float_class)))
                else:
                    out_tensors.append(Tensor(elements=np.zeros(in_tensors[0].shape.axis[0], dtype=Tensor.float_class)))

            layer.forward(in_tensors, out_tensors)
            self.caches.append(out_tensors)
            # in_tensors von nächstem Layer sind out_tensors dieses Layers
            in_tensors = out_tensors

        # gibt die out_tensoren des letzten Layers zurück
        return out_tensors

    def backprop(self, data):
        for i in reversed(range(len(self.layers))):
            layer = self.layers[i]
            out_tensors = self.caches[i + 1]
            in_tensors = self.caches[i]  # use input if it's the first layer

            layer.backward(out_tensors=out_tensors, in_tensors=in_tensors)

            if isinstance(layer, FullyConnectedLayer):
                layer.calculate_delta_weights(out_tensors, in_tensors)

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

    def get_weights(self) -> List[npt.NDArray]:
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

    def save_params(self, folder_path):
        layer_data = [layer.to_dict() for layer in self.layers]
        with open(folder_path, "w") as file:
            json.dump({"layers": layer_data}, file)

        for i in range(len(self.layers)):
            self.layers[i].save_params(folder_path=folder_path + "_layer" + str(i))

    def load_params(self, folder_path):
        with open(folder_path, "r") as file:
            data = json.load(file)

        self.layers = [FullyConnectedLayer.from_dict(layer_info) for layer_info in data["layers"]]

        for i in range(len(self.layers)):
            print(folder_path + "_layer" + str(i))
            self.layers[i].load_params(folder_path=folder_path + "_layer" + str(i))

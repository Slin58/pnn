import json
import numpy
from layer_interface import LayerInterface
from input_layer import InputLayer
from network import Network
from fully_connected_layer import FullyConnectedLayer
from tensor import Tensor, Shape
from activations.relu_layer import ActivationsReLULayer
from softmax_layer import SoftmaxOutputLayer 

if __name__ == '__main__':
    #input_layer1 = InputLayer[LayerInterface()]

    #network = Network(input_layer=input_layer1, layers=[], delta_params=[], caches=None)
    #network.save_params("sample.json")
    #network.load_params("sample.json")
    connected = FullyConnectedLayer(weight_matrix=[[1,2,1],[1,2,0],[1,1,1]], biases=[3,2])

    t = connected.forward(in_tensors=[Tensor(elements=[1,2,3], shape=Shape(axis= [3]), deltas=None)], out_tensor=[Tensor(elements=[0,0], shape=Shape(axis= [2]), deltas=None)])

    print(t[0].elements)

    # todo different Layers: Fully Connected Layers, Activation (Relu, Sigmoid, TanH), Softmax
    # todo loss function -> Cross-Entropy, Mean-Squared Error
    # todo Optimizer: Standard Stochastik Gradient Descent
    # todo Gewichtsinitialisierung: Zufällig zwischen [-0.5, 0,5] -> dafür gesamtes Netz durchlaufen


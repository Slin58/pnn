import json
import numpy
#from keras.datasets import mnist
from layer_interface import LayerInterface
from input_layer import InputLayer
from network import Network


if __name__ == '__main__':
    input_layer1 = InputLayer[LayerInterface()]

    network = Network(input_layer=input_layer1, layers=[], delta_params=[], caches=None)
    network.save_params("sample.json")
    network.load_params("sample.json")

    # todo different Layers: Fully Connected Layers, Activation (Relu, Sigmoid, TanH), Softmax
    # todo loss function -> Cross-Entropy, Mean-Squared Error
    # todo Optimizer: Standard Stochastik Gradient Descent
    # todo Gewichtsinitialisierung: Zufällig zwischen [-0.5, 0,5] -> dafür gesamtes Netz durchlaufen

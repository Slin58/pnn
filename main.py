import json
import numpy as np
from layer_interface import LayerInterface
from input_layer import InputLayer
from network import Network
from fully_connected_layer import FullyConnectedLayer
from tensor import Tensor, Shape
from activations.relu_layer import ActivationsReLULayer
from softmax_layer import SoftmaxOutputLayer


if __name__ == '__main__':
    network = Network(input_layer=InputLayer(), layers=[FullyConnectedLayer(amount_nodes_in=3, amount_nodes_out=2)],
                      delta_params=[], caches="sample.json")

    network.initialize_params_random()

    # test FullyConnectedLayer forward:
    network.layers[0].initialize_weights_bias(
        weights=Tensor(
            elements=np.array(
                [[1.0, 2.0, 1.0], [1.0, 2.0, 0.0]]
            )
        ),
        bias=Tensor(elements=np.array([3, 2]))
    )

    print("Output: ", network.layers[0].forward(in_tensors=[Tensor(elements=np.array([1.0, 2.0, 3.0], dtype=np.float64))],
                          out_tensor=[Tensor(elements=np.array([0, 0], dtype=np.float64))])[0].elements)

    print(network.layers[0].weight_matrix.elements)

    # todo different Layers: Fully Connected Layers, Activation (Relu, Sigmoid, TanH), Softmax
    # todo loss function -> Cross-Entropy, Mean-Squared Error
    # todo Optimizer: Standard Stochastik Gradient Descent
    # todo Gewichtsinitialisierung: Zufällig zwischen [-0.5, 0,5] -> dafür gesamtes Netz durchlaufen

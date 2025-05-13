import json
import numpy as np
from layer_interface import LayerInterface
from input_layer import InputLayer
from network import Network
from fully_connected_layer import FullyConnectedLayer
from tensor import Tensor, Shape
from activations.relu_layer import ActivationsReLULayer
from softmax_layer import SoftmaxOutputLayer
from sgd_trainer import SGDTrainer
from loss.mean_squared_error import MeanSquaredError
from batch_generator import BatchGenerator
from mnist_dataset import MNISTDataset

if __name__ == '__main__':
    network = Network(input_layer=InputLayer(), layers=[FullyConnectedLayer(in_shape=Shape(axis=[784, 1]), out_shape=Shape(axis=[10, 1])),
                                                        SoftmaxOutputLayer(in_shape=Shape([10,1]), out_shape=Shape([10,1]))],
                                                        #FullyConnectedLayer(in_shape=Shape(axis=[50, 1]), out_shape=Shape(axis=[50, 1])),
                                                        #FullyConnectedLayer(in_shape=Shape(axis=[50, 1]), out_shape=Shape(axis=[1, 1]))],
                      delta_params=[], caches=[])

    sgd = SGDTrainer(loss=MeanSquaredError(), learningRate=0.001, amountEpochs=2)
    sgd.optimize(network=network, mnist=MNISTDataset())
    print("Weights: ", network.get_weights())

    """
    # test FullyConnectedLayer forward:
    network.layers[0].initialize_weights_bias(weights=Tensor(elements=np.array([[1.0, 2.0, 1.0], [1.0, 2.0, 0.0]])),
                                              bias=Tensor(elements=np.array([3, 2])))
    result_forward = \
        network.layers[0].forward(in_tensors=[Tensor(elements=np.array([1.0, 2.0, 3.0], dtype=np.float64))],
                                  out_tensors=[Tensor(elements=np.array([0, 0], dtype=np.float64))])

    print("Weight Matrix: ", network.layers[0].weight_matrix.elements)
    print("Forward: ", result_forward[0].elements)
    """


    """
    network = Network(input_layer=InputLayer(), layers=[FullyConnectedLayer(in_shape=Shape(axis=[3, 1]), out_shape=Shape(axis=[2, 1]))],
                      delta_params=[], caches="sample.json")


    # test FullyConnectedLayer forward:
    for x in range(0, 0):
        list_in_tensors = [Tensor(elements=np.array([1.0, 2.0, 3.0], dtype=np.float64)),
                           Tensor(elements=np.array([2.0, 3.0, 1.0], dtype=np.float64)),
                           Tensor(elements=np.array([3.0, 1.0, 2.0], dtype=np.float64))]
        list_out_tensors = [Tensor(elements=np.array([0, 0], dtype=np.float64)),
                            Tensor(elements=np.array([0, 0], dtype=np.float64)),
                            Tensor(elements=np.array([0, 0], dtype=np.float64))]
        result_forward = network.layers[0].forward(in_tensors=list_in_tensors, out_tensors=list_out_tensors)

        print("Forward 0: ", result_forward[0].elements)
        print("Forward 1: ", result_forward[1].elements)
        print("Forward 2: ", result_forward[2].elements)

        # test ErrorFunctions todo -> berechnet Fehler im letztem Layer und daraus resultierende deltas
        result_forward[0].deltas = np.array([(2 / 3) * (result_forward[0].elements[0] - 6), (2 / 3) * (result_forward[0].elements[1] - 3)])
        result_forward[1].deltas = np.array([(2 / 3) * (result_forward[1].elements[0] - 6), (2 / 3) * (result_forward[1].elements[1] - 5)])
        result_forward[2].deltas = np.array([(2 / 3) * (result_forward[2].elements[0] - 6), (2 / 3) * (result_forward[2].elements[1] - 4)])

        print("\nDelta Loss Funktion 0: ", result_forward[0].deltas)
        print("Delta Loss Funktion 1: ", result_forward[1].deltas)
        print("Delta Loss Funktion 2: ", result_forward[2].deltas)
        print("Fehler MAE: ", (np.abs(result_forward[0].elements[1] - 3)
                               + np.abs(result_forward[1].elements[1] - 5)
                               + np.abs(result_forward[2].elements[1] - 4)) / 3)
        print("Fehler MSE: ", (np.power(result_forward[0].elements[1] - 3, 2)
                               + np.power(result_forward[1].elements[1] - 5, 2)
                               + np.power(result_forward[2].elements[1] - 4, 2)) / 3)

        # test FullyConnectedLayer backward
        result_backward = network.layers[0].backward(out_tensors=result_forward, in_tensors=list_in_tensors)

        print("\nBackward 0: ", result_backward[0].deltas)
        print("Backward 1: ", result_backward[1].deltas)
        print("Backward 2: ", result_backward[2].deltas)

        network.layers[0].calculate_delta_weights(out_tensors=result_forward, in_tensors=result_backward)

        print("Delta Weights: ")
        print(network.layers[0].weight_matrix.deltas)
        print("New Weights: ")
        new_weights = network.layers[0].weight_matrix.elements - (network.layers[0].weight_matrix.deltas * 0.1)
        print(new_weights)

        print("New Bias: ")
        new_bias = network.layers[0].bias_matrix.elements - (network.layers[0].bias_matrix.deltas * 0.1)
        print(new_bias)
        new_bias = network.layers[0].bias_matrix.elements
        network.layers[0].initialize_weights_bias(weights=Tensor(elements=new_weights), bias=Tensor(new_bias))

        print("Forward 0: ", result_forward[0].elements)
        print("Forward 1: ", result_forward[1].elements)
        print("Forward 2: ", result_forward[2].elements)

        # test ErrorFunctions todo -> berechnet Fehler im letztem Layer und daraus resultierende deltas
        result_forward[0].deltas = np.array([(2 / 3) * (result_forward[0].elements[0] - 6), (2 / 3) * (result_forward[0].elements[1] - 3)])
        result_forward[1].deltas = np.array([(2 / 3) * (result_forward[1].elements[0] - 6), (2 / 3) * (result_forward[1].elements[1] - 5)])
        result_forward[2].deltas = np.array([(2 / 3) * (result_forward[2].elements[0] - 6), (2 / 3) * (result_forward[2].elements[1] - 4)])

        print("\nDelta Loss Funktion 0: ", result_forward[0].deltas)
        print("Delta Loss Funktion 1: ", result_forward[1].deltas)
        print("Delta Loss Funktion 2: ", result_forward[2].deltas)
        print("Fehler MAE: ", (np.abs(result_forward[0].elements[1] - 3)
                               + np.abs(result_forward[1].elements[1] - 5)
                               + np.abs(result_forward[2].elements[1] - 4)) / 3)
        print("Fehler MSE: ", (np.pow(result_forward[0].elements[1] - 3, 2)
                               + np.pow(result_forward[1].elements[1] - 5, 2)
                               + np.pow(result_forward[2].elements[1] - 4, 2)) / 3)

        # test FullyConnectedLayer backward
        result_backward = network.layers[0].backward(out_tensors=result_forward, in_tensors=list_in_tensors)

        print("\nBackward 0: ", result_backward[0].deltas)
        print("Backward 1: ", result_backward[1].deltas)
        print("Backward 2: ", result_backward[2].deltas)

        network.layers[0].calculate_delta_weights(out_tensors=result_forward, in_tensors=result_backward)

        print("Delta Weights: ")
        print(network.layers[0].weight_matrix.deltas)
        print("New Weights: ")
        new_weights = network.layers[0].weight_matrix.elements - (network.layers[0].weight_matrix.deltas * 0.1)
        print(new_weights)

        print("New Bias: ")
        new_bias = network.layers[0].bias_matrix.elements - (network.layers[0].bias_matrix.deltas * 0.1)
        print(new_bias)
        new_bias = network.layers[0].bias_matrix.elements
        network.layers[0].initialize_weights_bias(weights=Tensor(elements=new_weights), bias=Tensor(new_bias))

        # todo loss function -> Cross-Entropy, Mean-Squared Error
        # todo Optimizer: Standard Stochastik Gradient Descent
        """

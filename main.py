import os

from layer.input_layer import InputLayer
from network import Network
from layer.fully_connected_layer import FullyConnectedLayer
from tensor import Shape, Tensor
from activations.relu_layer import ActivationsReLULayer
from activations.tanh_layer import ActivationsTanhLayer
from activations.softmax_layer import SoftmaxOutputLayer
from sgd_trainer import SGDTrainer
from mnist_dataset import MNISTDataset
from activations.sigmoid_layer import ActivationsSigmoidLayer
from loss.cross_entropy import CrossEntropy
from mnist_dataset import MNISTDataset
from loss.mean_squared_error import MeanSquaredError
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

# Timer
import time

import cProfile
import pstats


def train(data_train, labels_array_train):
    network = Network(
        input_layer=InputLayer(),
        layers=[
            FullyConnectedLayer(in_shape=Shape(axis=[784, 1]), out_shape=Shape(axis=[200, 1])),
            ActivationsReLULayer(),
            FullyConnectedLayer(in_shape=Shape(axis=[200, 1]), out_shape=Shape(axis=[80, 1])),
            ActivationsReLULayer(),
            FullyConnectedLayer(in_shape=Shape(axis=[80, 1]), out_shape=Shape(axis=[10, 1])),
            SoftmaxOutputLayer()
        ],
        delta_params=[],
        caches=[],
    )

    # train
    sgd = SGDTrainer(loss=CrossEntropy(), learningRate=0.05, batchSize=10, amountEpochs=10) #0.05 400 100 -> 8 sek über 80 %
    sgd.optimize(network=network, data=data_train, labels=labels_array_train, singleBatches=True)
    return network


if __name__ == '__main__':
    # todo einfach hiermit? statt mnist_dataset und aufruf nicht in sgd sondern hier und daten an sgd trainer
    mnist = fetch_openml("mnist_784", version=1, as_frame=False)
    data_train, data_test, labels_train, labels_test = train_test_split(mnist.data, mnist.target, test_size=0.2, random_state=0)
    target = mnist.target.astype(int)

    labels_array_train = np.zeros((target.size, 10), dtype=np.float32)
    for label_array_train, label_train in zip(labels_array_train, labels_train):
        label_array_train[int(label_train)] = 1
    labels_array_train = [Tensor(a) for a in labels_array_train]

    labels_array_test = np.zeros((target.size, 10), dtype=np.float32)
    for label_array_test, label_test in zip(labels_array_test, labels_test):
        label_array_test[int(label_test)] = 1
    labels_array_test = [Tensor(a) for a in labels_array_test]

    start_time = time.time()

    with open("profile_output.txt", "w") as f:
        profiler = cProfile.Profile()
        profiler.enable()

        network = train(data_train, labels_array_train)

        profiler.disable()
        ps = pstats.Stats(profiler, stream=f).sort_stats("cumulative")
        ps.print_stats()

    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Elapsed time: {elapsed_time:.2f} seconds")


    #mnist_test = MNISTDataset()     # Calls it twice, should be solved better :(
    correctly_predicted = 0
    total_number = 0

    for data, label in zip(data_test, labels_array_test):
        #data = mnist_test.data[i:i + 1]
        #labels = mnist_test.labels[i:i + 1]

        predicted = network.forward([data])
        predicted_label = np.argmax(predicted[0].elements)
        true_label = np.argmax(label.elements)

        if predicted_label == true_label:
            correctly_predicted += 1
        total_number += 1

    accuracy = correctly_predicted / total_number * 100
    print("------------------- Test Model ------------------------")
    print(f"Correctly Predicted: {correctly_predicted}")
    print(f"Total Number: {total_number}")
    print(f"Accuracy: {accuracy:.2f}%")

    network.save_params(folder_path="networks_saved", name="test2")
    network.load_params(folder_path="networks_saved", name="test2")

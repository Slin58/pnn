from layer.input_layer import InputLayer
from network import Network
from layer.fully_connected_layer import FullyConnectedLayer
from tensor import Shape
from activations.relu_layer import ActivationsReLULayer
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


def main():
    network = Network(
        input_layer=InputLayer(),
        layers=[
            FullyConnectedLayer(in_shape=Shape(axis=[784, 1]), out_shape=Shape(axis=[512, 1])),
            ActivationsSigmoidLayer(),
            FullyConnectedLayer(in_shape=Shape(axis=[512, 1]), out_shape=Shape(axis=[256, 1])),
            ActivationsSigmoidLayer(),
            FullyConnectedLayer(in_shape=Shape(axis=[256, 1]), out_shape=Shape(axis=[128, 1])),
            ActivationsSigmoidLayer(),
            FullyConnectedLayer(in_shape=Shape(axis=[128, 1]), out_shape=Shape(axis=[10, 1])),
            SoftmaxOutputLayer()
        ],
        delta_params=[],
        caches=[],
    )

    # train
    sgd = SGDTrainer(loss=CrossEntropy(), learningRate=0.1, amountEpochs=1000)
    sgd.optimize(network=network, mnist=MNISTDataset())
    return network


if __name__ == '__main__':
    # todo einfach hiermit? statt mnist_dataset und aufruf nicht in sgd sondern hier und daten an sgd trainer
    # mnist = fetch_openml("mnist_784", version=1, as_frame=False)
    # data_train, data_test, label_train, label_test = train_test_split(mnist.data, mnist.target, test_size=0.2, random_state=0)

    with open("profile_output.txt", "w") as f:
        profiler = cProfile.Profile()
        profiler.enable()

        network = main()

        profiler.disable()
        ps = pstats.Stats(profiler, stream=f).sort_stats("cumulative")
        ps.print_stats()

        # --- Test Network ---
        mnist = MNISTDataset()
        i = np.random.randint(0, 1000)
        data = mnist.data[i - 1:i]
        labels = mnist.labels[i - 1:i]

        predicted = network.forward(data)
        print("\n---------------------------")
        print("Expected Label: ", labels[0].elements)
        print("Predicted Label: ", predicted[0].elements)

    start_time = time.time()

    network = main()

    # End the timer
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Elapsed time: {elapsed_time:.2f} seconds")

    # --- Test Network ---
    mnist = MNISTDataset()
    i = np.random.randint(0, 1000)
    data = mnist.data[i - 1:i]
    labels = mnist.labels[i - 1:i]

    predicted = network.forward(data)
    print("\n---------------------------")
    print("Expected Label: ", labels[0].elements)
    print("Predicted Label: ", predicted[0].elements)

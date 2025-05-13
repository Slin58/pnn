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

# Timer
import time

if __name__ == '__main__':

    start_time = time.time()

    network = Network(
        input_layer=InputLayer(),
        layers=[
            FullyConnectedLayer(in_shape=Shape(axis=[784, 1]), out_shape=Shape(axis=[392, 1])),
            ActivationsReLULayer(),
            FullyConnectedLayer(in_shape=Shape(axis=[392, 1]), out_shape=Shape(axis=[150, 1])),
            ActivationsSigmoidLayer(),
            FullyConnectedLayer(in_shape=Shape(axis=[150, 1]), out_shape=Shape(axis=[50, 1])),
            ActivationsSigmoidLayer(),
            FullyConnectedLayer(in_shape=Shape(axis=[50, 1]), out_shape=Shape(axis=[10, 1])),
            SoftmaxOutputLayer()
        ],
        delta_params=[],
        caches=[]
    )

    sgd = SGDTrainer(loss=MeanSquaredError(), learningRate=0.01, amountEpochs=150)
    sgd.optimize(network=network, mnist=MNISTDataset())


    # End the timer
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Elapsed time: {elapsed_time:.2f} seconds")


    # --- Test Network ---
    mnist = MNISTDataset()
    i = np.random.randint(1000, 1500)
    data = mnist.data[i - 1:i]
    labels = mnist.labels[i - 1:i]

    predicted = network.forward(data)
    print("\n---------------------------")
    print("Expected Label: ", labels[0].elements)
    print("Predicted Label: ", predicted[0].elements)



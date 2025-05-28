from layer.input_layer import InputLayer
from network import Network
from layer.fully_connected_layer import FullyConnectedLayer
from tensor import Shape
from activations.softmax_layer import SoftmaxOutputLayer
from sgd_trainer import SGDTrainer
from activations.sigmoid_layer import ActivationsSigmoidLayer
from loss.cross_entropy import CrossEntropy
from mnist_dataset import MNISTDataset
from test_model import TestModel
from layer_2D.input_layer_2D import InputLayer2D
from layer_2D.convolution_layer import Conv2DLayer

# Timer
import time

if __name__ == '__main__':
    mnist = MNISTDataset()
    labels_array_train, labels_array_test, data_train, data_test = mnist.load_mnist_data()

    start_time = time.time()

    # Verhältnis out_shape abhängig von in_shape, kernel und stride:
    # out_shape = (in_shape - kernel) / stride + 1
    network = Network(
        input_layer=InputLayer2D(),
        layers=[
            Conv2DLayer(in_shape=Shape(axis=[28, 28, 1]), out_shape=Shape(axis=[25, 25, 2]), kernel_size=Shape(axis=[4, 4]), num_filters=2),

            #FullyConnectedLayer(in_shape=Shape(axis=[784, 1]), out_shape=Shape(axis=[200, 1])),
            #ActivationsSigmoidLayer(),
            #FullyConnectedLayer(in_shape=Shape(axis=[200, 1]), out_shape=Shape(axis=[80, 1])),
            #ActivationsSigmoidLayer(),
            #FullyConnectedLayer(in_shape=Shape(axis=[80, 1]), out_shape=Shape(axis=[10, 1])),
            #SoftmaxOutputLayer()
        ],
        delta_params=[],
        caches=[],
    )
    print(network.forward(data_train[0:0+1])[0].elements)

    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Elapsed time: {elapsed_time:.2f} seconds")

    #test_model = TestModel()
    #test_model.test_model(network=network, data_test=data_test, labels_array_test=labels_array_test)

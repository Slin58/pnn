from activations.relu_layer import ActivationsReLULayer
from layer.input_layer import InputLayer
from network import Network
from layer.fully_connected_layer import FullyConnectedLayer
from layer.flatten import Flatten
from tensor import Shape
from activations.softmax_layer import SoftmaxOutputLayer
from sgd_trainer import SGDTrainer
from activations.sigmoid_layer import ActivationsSigmoidLayer
from loss.cross_entropy import CrossEntropy
from mnist_dataset import MNISTDataset
from test_model import TestModel
from layer_2D.input_layer_2D import InputLayer2D
from layer_2D.convolution_layer import Conv2DLayer
from layer_2D.pooling_2D_layer import Pooling2DLayer, PoolingType

# Timer
import time
import cProfile
import pstats


def train(data_train, labels_array_train):
    mnist = MNISTDataset()
    labels_array_train, labels_array_test, data_train, data_test = mnist.load_mnist_data()

    start_time = time.time()

    # Verhältnis out_shape abhängig von in_shape, kernel und stride:
    # out_shape = (in_shape - kernel) / stride + 1
    network = Network(
        input_layer=InputLayer2D(),
        layers=[
            Conv2DLayer(in_shape=Shape(axis=[28, 28, 1]), out_shape=Shape(axis=[26, 26, 2]),
                        kernel_size=Shape(axis=[3, 3]), num_filters=2),
            Pooling2DLayer(in_shape=Shape(axis=[26, 26, 2]), out_shape=Shape(axis=[13, 13, 2]),
                           kernel_size=Shape(axis=[2, 2]), pooling_type=PoolingType.MAX, stride=Shape(axis=[2, 2])),
            Flatten(in_shape=Shape(axis=[13, 13, 2]), out_shape=Shape(axis=[338, ])),
            FullyConnectedLayer(in_shape=Shape(axis=[338, ]), out_shape=Shape(axis=[200, ])),
            ActivationsSigmoidLayer(),
            FullyConnectedLayer(in_shape=Shape(axis=[200, ]), out_shape=Shape(axis=[80, ])),
            ActivationsSigmoidLayer(),
            FullyConnectedLayer(in_shape=Shape(axis=[80, ]), out_shape=Shape(axis=[10, ])),
            SoftmaxOutputLayer()
        ],
        delta_params=[],
        caches=[],
    )
    #network.load_params(folder_path="networks_saved", name="Bestmodel2")
    sgd = SGDTrainer(loss=CrossEntropy(), learningRate=0.0005, batchSize=100, amountEpochs=10)
    sgd.optimize(network=network, data=data_train, labels=labels_array_train, singleBatches=True)
    return network


if __name__ == '__main__':
    mnist = MNISTDataset()
    labels_array_train, labels_array_test, data_train, data_test = mnist.load_mnist_data()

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

    test_model = TestModel()
    test_model.test_model(network=network, data_test=data_test[:10_000], labels_array_test=labels_array_test[:10_000])

    network.save_params(folder_path="networks_saved", name="Bestmodel2")

from layer.fully_connected_layer import FullyConnectedLayer
from loss.loss_interface import LossInterface
import numpy as np


class SGDTrainer:

    def __init__(self, loss: LossInterface, learningRate: float, amountEpochs: int, batchSize: int = 1,
                 shuffle: bool = True):
        self.loss = loss
        self.batchSize = batchSize
        self.learningRate = learningRate
        self.amountEpochs = amountEpochs
        self.shuffle = shuffle

    def optimize(self, network, mnist):  # todo nur batchSize an Daten aus mnist, shuffle

        for epoch in range(self.amountEpochs):

            i = np.random.randint(low=0, high=60_000)
            data = mnist.data[i:i+1]
            labels = mnist.labels[i:i+1]
            predicted = network.forward(data)
            # print("Expected Label: ", labels[0].elements)
            # print("Predicted Label: ", predicted[0].elements)
            forward = self.loss.forward(predictions=predicted, labels=labels)
            print("Loss: ", forward)
            loss = self.loss.backward(predictions=predicted, labels=labels)
            # print("Loss einzeln:", loss[0].elements, "\nLoss deltas: ", loss[0].deltas)

            network.backprop(data=mnist.data)

            for layer in network.layers:
                if isinstance(layer, FullyConnectedLayer):
                    layer.weights.elements -= self.learningRate * layer.weights.deltas
                    layer.bias.elements -= self.learningRate * layer.bias.deltas

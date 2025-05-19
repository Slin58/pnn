from layer.fully_connected_layer import FullyConnectedLayer
from loss.loss_interface import LossInterface
import numpy as np

from tensor import Tensor


class SGDTrainer:

    def __init__(self, loss: LossInterface, learningRate: float, amountEpochs: int, batchSize: int = 1,
                 shuffle: bool = True):
        self.loss = loss
        self.batchSize = batchSize
        self.learningRate = learningRate
        self.amountEpochs = amountEpochs
        self.shuffle = shuffle

    def optimize(self, network, data: list[Tensor], labels: list[Tensor], singleBatches: bool):

        for epoch in range(self.amountEpochs):
            if singleBatches:
                for i in range(self.batchSize):
                    batch_data = data[i:]
                    batch_labels = labels[i:]
                    predicted = network.forward(batch_data)
                    # print("Expected Label: ", batch_labels[0].elements)
                    # print("Predicted Label: ", predicted[0].elements)
                    forward = self.loss.forward(predictions=predicted, labels=batch_labels)
                    print("Epoch: " + str(epoch + 1) + " Loss: ", forward)
                    loss = self.loss.backward(predictions=predicted, labels=batch_labels)
                    # print("Loss einzeln:", loss[0].elements, "\nLoss deltas: ", loss[0].deltas)

                    network.backprop()

                    for layer in network.layers:
                        if isinstance(layer, FullyConnectedLayer):
                            layer.weights.elements -= self.learningRate * layer.weights.deltas
                            layer.bias.elements -= self.learningRate * layer.bias.deltas

            else:

                if self.batchSize < len(data):
                    indices = np.random.choice(len(data), size=self.batchSize, replace=False)
                    batch_data = [data[i] for i in indices]
                    batch_labels = [labels[i] for i in indices]
                else:
                    batch_data = data
                    batch_labels = labels

                predicted = network.forward(batch_data)
                #print("Expected Label: ", batch_labels[0].elements)
                #print("Predicted Label: ", predicted[0].elements)
                forward = self.loss.forward(predictions=predicted, labels=batch_labels)
                print("Epoch: " + str(epoch+1) + " Loss: ", forward)
                loss = self.loss.backward(predictions=predicted, labels=batch_labels)
                # print("Loss einzeln:", loss[0].elements, "\nLoss deltas: ", loss[0].deltas)

                network.backprop()

                for layer in network.layers:
                    if isinstance(layer, FullyConnectedLayer):
                        layer.weights.elements -= self.learningRate * layer.weights.deltas
                        layer.bias.elements -= self.learningRate * layer.bias.deltas

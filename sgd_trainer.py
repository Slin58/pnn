from fully_connected_layer import FullyConnectedLayer
from loss.loss_interface import LossInterface
import numpy as np

class SGDTrainer():

    def __init__(self, loss: LossInterface, learningRate: float, amountEpochs: int , batchSize: int=1, shuffle: bool=True):
        self.loss = loss
        self.batchSize = batchSize
        self.learningRate = learningRate
        self.amountEpochs = amountEpochs
        self.shuffle = shuffle

    def optimize(self, network, mnist):  # todo nur batchSize an Daten aus mnist, shuffle

        i = np.random.randint(0, 1000)
        mnist.data = mnist.data[i-1:i]
        mnist.labels = mnist.labels[i-1:i]
        print(type(mnist.data))

        for epoch in range(self.amountEpochs):

            predicted = network.forward(mnist.data)
            print("Expected Label: ", mnist.labels[0].elements)
            print("Predicted Label: ", predicted[0].elements)
            forward = self.loss.forward(predictions=predicted, labels=mnist.labels)
            print("Loss: ", forward)
            loss = self.loss.backward(predictions=predicted, labels=mnist.labels)
            #print("Loss einzeln:", loss[0].elements, "\nLoss deltas: ", loss[0].deltas)

            network.backprop(data=mnist.data)

            for layer in network.layers:
                if isinstance(layer, FullyConnectedLayer):
                    #print("Weight: ", layer.weights.elements)
                    #print("Weight Size: ", layer.weights.elements.shape)
                    #print("Weight Deltas: ", layer.weights.deltas)
                    #print("Weight Sorted: ", layer.weights.deltas)
                    #print("weight Deltas Size: ", layer.weights.deltas.shape)
                    layer.weights.elements -= self.learningRate * layer.weights.deltas
                    layer.bias.elements -= self.learningRate * layer.bias.deltas

from fully_connected_layer import FullyConnectedLayer
from loss.loss_interface import LossInterface

class SGDTrainer():

    def __init__(self, loss: LossInterface, learningRate: float, amountEpochs: int , batchSize: int=1, shuffle: bool=True):
        self.loss = loss
        self.batchSize = batchSize
        self.learningRate = learningRate
        self.amountEpochs = amountEpochs
        self.shuffle = shuffle

    def optimize(self, network, mnist):  # todo nur batchSize an Daten aus mnist, shuffle

        mnist.data = mnist.data[0:50]
        mnist.labels = mnist.labels[0:50]
        print("label:", type(mnist.labels[0]))

        for epoch in range(self.amountEpochs):
            predicted = network.forward(mnist.data)
            forward = self.loss.forward(predictions=predicted, labels=mnist.labels)
            print("Loss: ", forward)
            loss = self.loss.backward(predicted, mnist.labels)
            
            network.backprop(in_tensors=predicted, out_tensors=loss) #todo outputs falsch wahrscheinlich

            for layer in network.layers:
                if isinstance(layer, FullyConnectedLayer):
                    layer.weights.elements -= self.learningRate * layer.weights.deltas
                    layer.bias.elements -= self.learningRate * layer.bias.deltas

import numpy as np
from network import Network
from tensor import Tensor
from typing import List, Tuple
from batch_generator import BatchGenerator
from loss.loss_interface import LossInterface 
import logging


class SGDFlavor:
    """Base class for parameter‐update “flavors”."""
    def update(self, params: List[Tuple[np.ndarray]], grads: List[Tuple[np.ndarray]]):
        """
        Given:
          params: list of numpy arrays,
          grads:  list of numpy arrays (same shapes),
        perform in‐place parameter update.
        """
        raise NotImplementedError


class VanillaSGD(SGDFlavor):
    def __init__(self, lr=1e-3):
        self.lr = lr

    def update(self, params, grads):
        for p, g in zip(params, grads):
            w, b = p
            # Update weights in the direction of the gradient
            # with a learning rate
            # new_weight = existing_weight — learning_rate * gradient
            # if learning rate is too small, gradient descent can be slow
            # if learning rate is too large, gradient descent can overshoot the minimum
            w -= self.lr * g 
            b -= self.lr * g



class SGDTrainer:
    """
    Stochastic‐gradient‐descent‐based trainer.
    """
    def __init__(
        self,
        batch_generator: BatchGenerator,
        loss: LossInterface,
        update_mechanism: SGDFlavor = VanillaSGD(),
    ):
        
        self.batch_generator = batch_generator
        self.loss = loss
        self.update_mechanism = update_mechanism

        self.history = []




    def optimize(self, network: Network): 
        """
        Run SGD for `num_epochs` over `data` on `network`.

        network must have:
          - network.params: list of np.arrays
          - network.grads:  list of np.arrays (populated by compute_loss_and_grads)
          - compute_loss_and_grads(X_batch, y_batch) → scalar loss
        data must be a list of Tensors, labels must be a list of Tensors.
        """
        self.history = []

        for epoch, data, labels in self.batch_generator:

            # Forward
            predicted = network.forward(data) #Input layer converts data to Tensors
            loss_value = self.loss.forward(
                predicted,
                [Tensor(a) for a in labels],# Convert from numpy arrays to Tensors
                )
            
            logging.info(f"Epoch {epoch}: Loss = {loss_value}")
            
            # Backward
            predicted = self.loss.backward(
                predicted,
                [Tensor(a) for a in labels],# Convert from numpy arrays to Tensors
                )
            network.backprop()

            # Update params (weights and biases)
            params = network.get_params()
            grads = network.get_deltas()
            self.update_mechanism.update(params, grads)
            self.history.append(loss_value)






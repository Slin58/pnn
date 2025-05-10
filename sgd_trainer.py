import numpy as np
from network import Network
from tensor import Tensor
from typing import List, Tuple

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
            w -= self.lr * g
            b -= self.lr * g



class SGDTrainer:
    """
    Stochastic‐gradient‐descent‐based trainer.
    """
    def __init__(
        self,
        batch_size=1,
        num_epochs=10,
        shuffle=True,
        update_mechanism: SGDFlavor = VanillaSGD(),
    ):
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.shuffle = shuffle
        self.update_mechanism = update_mechanism


    def optimize(self, network: Network, data: List[Tensor], labels: List[Tensor]):
        """
        Run SGD for `num_epochs` over `data` on `network`.

        network must have:
          - network.params: list of np.arrays
          - network.grads:  list of np.arrays (populated by compute_loss_and_grads)
          - compute_loss_and_grads(X_batch, y_batch) → scalar loss
        data must be a list of Tensors, labels must be a list of Tensors.
        """
        N = len(data)

        history = []

        for epoch in range(1, self.num_epochs + 1):
            if self.shuffle:
                perm = np.random.permutation(N)
                data = [data[i] for i in perm]
                labels = [labels[i] for i in perm]


            epoch_loss = 0.0
            for i in range(0, N, self.batch_size):
                
                data_batch = data[i:i + self.batch_size]
                labels_batch = labels[i:i + self.batch_size]

                # forward & backward: populates network.grads
                loss = network.backprop(data_batch, labels_batch)
                epoch_loss += loss * len(data_batch)

                # update params in-place
                self.update_mechanism.update(params=network.get_params(), grads=network.get_deltas())

            avg_loss = epoch_loss / N
            history.append(avg_loss)
            print(f"[Epoch {epoch}/{self.num_epochs}] loss = {avg_loss:.6f}")

        return history






from layer_interface import LayerInterface
from tensor import Tensor, Shape

class InputLayer[T](LayerInterface):
    def __init__(self):
        super().__init__()

    def forward[T](self, in_tensor: [T]) -> Tensor:
        for r in in_tensor:
            print("")

        tensor = Tensor(elements=[], shape=Shape(axis=[28, 28]), deltas=[])

        # todo transformiert die Eingabedaten in für das Netz lesbare Tensoren
        return tensor
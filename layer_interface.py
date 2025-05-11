from tensor import Tensor
import json
from typing import List

class LayerInterface:
    def __init__(self):
        pass

    def forward(self, in_tensors: List[Tensor], out_tensors: List[Tensor]) -> List[Tensor]:
        pass  # todo

    def backward(self, out_tensors: List[Tensor], in_tensors: List[Tensor]):
        pass  # todo

    def calculate_delta_weights(self, out_tensors: List[Tensor], in_tensors: List[Tensor]):
        pass  # todo

    def save_params(self, folder_path):
        data = {"test": "test1"}
        with open(folder_path, "w") as file:
            json.dump(data, file)

    def load_params(self, folder_path):
        with open(folder_path, "r") as openfile:
            json_data = json.load(openfile)
            print(json_data)
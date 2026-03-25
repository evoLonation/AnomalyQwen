from abc import ABC, abstractmethod
from dataclasses import dataclass
import torch
from jaxtyping import Float


@dataclass
class DetectionResult:
    pred_scores: torch.Tensor
    anomaly_maps: torch.Tensor


class TensorDetector(ABC):
    def __init__(self, name: str):
        self._name = name

    @abstractmethod
    def __call__(
        self, images: Float[torch.Tensor, "N C H W"], class_name: str
    ) -> DetectionResult:
        pass

    def get_name(self) -> str:
        return self._name

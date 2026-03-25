from typing import Callable

from .detection_dataset import DetectionDataset
from .cached_impl import (
    MVTecAD,
    VisA,
    RealIAD,
    RealIADDevidedByAngle,
    MVTecLOCO,
    MPDD,
    BTech,
    _3CAD,
)


def get_dataset_by_name(dataset_name: str) -> DetectionDataset:
    registry: dict[str, Callable[[], DetectionDataset]] = {
        "mvtecad": MVTecAD,
        "visa": VisA,
        "realiad": RealIAD,
        "realiad_angle": RealIADDevidedByAngle,
        "mvtec_loco": MVTecLOCO,
        "mpdd": MPDD,
        "btad": BTech,
        "3cad": _3CAD,
    }
    key = dataset_name.lower()
    if key not in registry:
        raise ValueError(
            f"unknown dataset={dataset_name}, choices={sorted(registry.keys())}"
        )
    return registry[key]()


def parse_categories(categories: str) -> list[str] | None:
    cats = [x.strip() for x in categories.split(",") if x.strip()]
    if not cats:
        return None
    return cats

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from data.base import Dataset, DatasetOverrideGetItem
from data.detection_dataset import DetectionDataset, MetaSample, TensorSample
from data.utils import Transform


@dataclass
class BBoxMetaSample(MetaSample):
    bboxes: list[tuple[int, int, int, int]] = field(default_factory=list)


class BBoxDataset(DetectionDataset):
    def __init__(
        self,
        base_dataset: DetectionDataset,
        cache_dir: Path = Path("data_cache/bbox"),
    ):
        self._base_dataset = base_dataset
        self._cache_path = cache_dir / f"{base_dataset.get_name()}_bbox.json"
        self._bbox_cache: dict[str, list[list[list[int]]]] = {}
        self._load_or_build_cache()

    def __getattribute__(self, name: str) -> Any:
        try:
            return object.__getattribute__(self, name)
        except AttributeError:
            return self._base_dataset.__getattribute__(name)

    def get_tensor(self, category: str, transform: Transform) -> Dataset[TensorSample]:
        return self._base_dataset.get_tensor(category, transform)

    def get_bbox_meta(self, category: str) -> Dataset[BBoxMetaSample]:
        meta = self._base_dataset.get_meta(category)
        bbox_items = self._bbox_cache[category]

        def get_item(idx: int) -> BBoxMetaSample:
            sample = meta[idx]
            bboxes = [
                (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
                for box in bbox_items[idx]
            ]
            return BBoxMetaSample(
                image_path=sample.image_path,
                mask_path=sample.mask_path,
                label=sample.label,
                anomaly_type=sample.anomaly_type,
                bboxes=bboxes,
            )

        return DatasetOverrideGetItem(meta, get_item)

    def _load_or_build_cache(self) -> None:
        if self._cache_path.exists():
            with open(self._cache_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self._bbox_cache = payload["categories"]
            return

        self._cache_path.parent.mkdir(parents=True, exist_ok=True)

        categories: dict[str, list[list[list[int]]]] = {}
        for category in self._base_dataset.get_categories():
            category_data: list[list[list[int]]] = []
            meta = self._base_dataset.get_meta(category)
            for sample in meta:
                boxes = self._extract_bboxes_from_mask(sample.mask_path)
                category_data.append(boxes)
            categories[category] = category_data

        payload = {
            "dataset_name": self._base_dataset.get_name(),
            "categories": categories,
        }
        with open(self._cache_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

        self._bbox_cache = categories

    @staticmethod
    def _extract_bboxes_from_mask(mask_path: str | None) -> list[list[int]]:
        if mask_path is None:
            return []

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Failed to read mask: {mask_path}")

        binary = (mask > 0).astype(np.uint8)
        if not binary.any():
            return []

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
            binary,
            connectivity=4,
        )

        bboxes: list[list[int]] = []
        for label in range(1, num_labels):
            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            w = int(stats[label, cv2.CC_STAT_WIDTH])
            h = int(stats[label, cv2.CC_STAT_HEIGHT])
            if w <= 0 or h <= 0:
                continue
            bboxes.append([x, y, x + w, y + h])

        return bboxes

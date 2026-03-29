from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common.image import Image
from common.image_tool import aggregate_images, draw_bbox
from data.base import Dataset, DatasetOverrideGetItem
from data.detection_dataset import DetectionDataset, MetaSample, TensorSample
from data.transform import Transform


@dataclass
class BBoxMetaSample(MetaSample):
    bboxes: list[tuple[float, float, float, float]] = field(default_factory=list)


class BBoxDataset(DetectionDataset):
    def __init__(
        self,
        base_dataset: DetectionDataset,
        rebuild_cache: bool = False,
        morph_kernel_size: int = 40,
        drop_threshold_area: float = 0.0001,
        drop_threshold_num: int = 4,
    ):
        self._base_dataset = base_dataset
        self._cache_path = self.bbox_cache_dir / f"{base_dataset.get_name()}_bbox.json"
        self._rebuild_cache = rebuild_cache
        self._morph_kernel_size = morph_kernel_size
        self._drop_threshold_area = drop_threshold_area
        self._drop_threshold_num = drop_threshold_num
        self._bbox_cache: dict[str, list[list[list[float]]]] = {}
        self._load_or_build_cache()

    bbox_cache_dir: Path = Path("data_cache/bbox")
    bbox_view_dir: Path = Path("result_analysis/bbox_view")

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
                (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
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

    def generate_bbox_views(
        self,
        category: str,
        batch_size: int = 16,
        only_with_bbox: bool = True,
        resize: int = 256,
    ) -> None:
        meta = self.get_bbox_meta(category)
        output_dir = self.bbox_view_dir / self.get_name() / category
        output_dir.mkdir(parents=True, exist_ok=True)

        batch_images: list[Image] = []
        batch_id = 0
        for sample in meta:
            if only_with_bbox and len(sample.bboxes) == 0:
                continue

            image = Image.from_path(Path(sample.image_path)).to_rgb()
            for bbox in sample.bboxes:
                image = draw_bbox(image, bbox)
            image = image.resize(resize)
            batch_images.append(image)

            if len(batch_images) == batch_size:
                aggregate_images(batch_images, cols=4).save(
                    output_dir / f"{batch_id}.png"
                )
                batch_id += 1
                batch_images = []

        if len(batch_images) == 0 and batch_id == 0:
            return

        if len(batch_images) > 0:
            aggregate_images(batch_images, cols=4).save(output_dir / f"{batch_id}.png")

    def _load_or_build_cache(self) -> None:
        if self._cache_path.exists() and (not self._rebuild_cache):
            with open(self._cache_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self._bbox_cache = payload["categories"]
            return
        print(f"Building bbox cache for dataset: {self._base_dataset.get_name()}")
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)

        categories: dict[str, list[list[list[float]]]] = {}
        for category in self._base_dataset.get_categories():
            category_data: list[list[list[float]]] = []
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

    def _extract_bboxes_from_mask(self, mask_path: str | None) -> list[list[float]]:
        # 生成逻辑：首先直接从原始mask生成bbox，如果bbox数量过多（超过self._drop_threshold_num），则对mask进行形态学闭运算后再生成一次bbox
        # 最终超过阈值个数的且面积过低的bbox会被丢弃
        if mask_path is None:
            return []

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Failed to read mask: {mask_path}")

        binary = (mask > 0).astype(np.uint8)
        if not binary.any():
            return []

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=4
        )

        if num_labels - 1 > self._drop_threshold_num:
            print(f"Mask {mask_path} has {num_labels - 1} connected components, applying morphological closing.")
            kernel = np.ones(
                (self._morph_kernel_size, self._morph_kernel_size),
                dtype=np.uint8,
            )
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            if not binary.any():
                assert (
                    False
                ), f"After morphological operations, no foreground pixels remain in mask: {mask_path}"
                # return []

            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
                binary, connectivity=4
            )
            print(f"After morphological closing, {num_labels - 1} connected components remain in mask: {mask_path}")

        h_img, w_img = binary.shape
        bboxes: list[list[float]] = []
        boxes_with_area: list[tuple[int, list[float]]] = []
        for label in range(1, num_labels):
            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            w = int(stats[label, cv2.CC_STAT_WIDTH])
            h = int(stats[label, cv2.CC_STAT_HEIGHT])
            area = int(stats[label, cv2.CC_STAT_AREA])
            assert w > 0 and h > 0
            x1 = x / w_img
            y1 = y / h_img
            x2 = (x + w) / w_img
            y2 = (y + h) / h_img
            boxes_with_area.append((area, [x1, y1, x2, y2]))

        boxes_with_area.sort(key=lambda x: x[0], reverse=True)
        area_threshold = self._drop_threshold_area * w_img * h_img
        for i, (area, box) in enumerate(boxes_with_area):
            if i >= self._drop_threshold_num or area < area_threshold:
                break
            bboxes.append(box)
        return bboxes


if __name__ == "__main__":
    from data.cached_impl import VisA, MVTecAD, RealIAD

    # dataset = BBoxDataset(VisA(), rebuild_cache=True)
    dataset = BBoxDataset(MVTecAD(), rebuild_cache=True)
    # dataset = BBoxDataset(VisA(), rebuild_cache=True)
    # dataset = BBoxDataset(RealIAD(), rebuild_cache=True)
    # for category in dataset.get_categories():
    #     print(f"Generating bbox views for category: {category}")
    #     dataset.generate_bbox_views(category, only_with_bbox=True)

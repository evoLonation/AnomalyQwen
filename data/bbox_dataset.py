from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, cast, TYPE_CHECKING

import cv2
import numpy as np

from common.image import Image
from common.image_tool import aggregate_images, draw_bbox
from data.base import Dataset, DatasetInline, DatasetOverrideGetItem
from data.detection_dataset import DetectionDataset, MetaSample, TensorSample
from data.subset import SubDetectionDataset
from data.transform import Transform


@dataclass
class BBoxMeta:
    bboxes: list[tuple[float, float, float, float]] = field(default_factory=list)


class BBoxDataset(DetectionDataset):
    default_area_bins: list[float] = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 1.0]
    default_count_groups: dict[str, tuple[int, int]] = {
        "1": (1, 1),
        "2-3": (2, 3),
        ">=4": (4, 10**9),
    }

    def __init__(
        self,
        base_dataset: DetectionDataset,
        rebuild_cache: bool = False,
        morph_kernel_size: int = 40,
        drop_threshold_area: float = 0.0001,
        drop_threshold_num: int = 4,
    ):
        self._base_dataset = base_dataset
        self._cache_path = (
            self.bbox_cache_dir / f"{self._cache_key(base_dataset)}_bbox.json"
        )
        self._rebuild_cache = rebuild_cache
        self._morph_kernel_size = morph_kernel_size
        self._drop_threshold_area = drop_threshold_area
        self._drop_threshold_num = drop_threshold_num
        self._bbox_cache: dict[str, list[list[list[float]]]] = {}
        self._load_or_build_cache()
        self._inject_bbox_meta_info()

    bbox_cache_dir: Path = Path("data_cache/bbox")
    bbox_view_dir: Path = Path("result_analysis/bbox_view")

    @staticmethod
    def _cache_key(base_dataset: DetectionDataset) -> str:
        if not isinstance(base_dataset, SubDetectionDataset):
            return base_dataset.get_name()

        subset_signature = {
            category: indices
            for category, indices in sorted(base_dataset._category_indices.items())
        }
        digest = hashlib.sha1(
            json.dumps(subset_signature, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:12]
        return f"{base_dataset.get_name()}_subset_{digest}"

    def __getattribute__(self, name: str) -> Any:
        try:
            return object.__getattribute__(self, name)
        except AttributeError:
            return self._base_dataset.__getattribute__(name)

    def get_tensor(self, category: str, transform: Transform) -> Dataset[TensorSample]:
        return self._base_dataset.get_tensor(category, transform)

    def _inject_bbox_meta_sample(
        self,
        category: str,
        idx: int,
        meta_sample: MetaSample,
    ) -> MetaSample:
        if hasattr(meta_sample, "bboxes"):
            return meta_sample
        bboxes = [
            (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
            for box in self._bbox_cache[category][idx]
        ]
        return meta_sample.mixin(BBoxMeta(bboxes=bboxes))  # type: ignore

    def _inject_bbox_meta_info(self) -> None:
        meta_info = self._base_dataset.get_meta_info()
        for category in self._base_dataset.get_categories():
            base_meta = meta_info.category_datas[category]
            meta_info.category_datas[category] = DatasetOverrideGetItem(
                base_meta,
                lambda idx, category=category, base_meta=base_meta: self._inject_bbox_meta_sample(
                    category,
                    idx,
                    base_meta[idx],
                ),
            )

    @staticmethod
    def bbox_area(box: tuple[float, float, float, float] | list[float]) -> float:
        x1, y1, x2, y2 = [float(v) for v in box]
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @classmethod
    def summarize_bboxes(
        cls,
        bboxes: list[tuple[float, float, float, float]] | list[list[float]],
    ) -> tuple[int, float]:
        if len(bboxes) == 0:
            return 0, 0.0
        areas = [cls.bbox_area(box) for box in bboxes]
        return len(bboxes), float(sum(areas) / len(areas))

    def get_bbox_indices_filtered(
        self,
        category: str,
        bbox_count_range: tuple[int, int] | None = None,
        avg_bbox_area_range: tuple[float, float] | None = None,
    ) -> list[int]:
        meta = self.get_meta(category)
        indices: list[int] = []
        for idx, sample in enumerate(meta):
            sample = cast(Any, sample)
            bbox_count, avg_bbox_area = self.summarize_bboxes(sample.bboxes)
            if bbox_count_range is not None:
                min_count, max_count = bbox_count_range
                if not (min_count <= bbox_count <= max_count):
                    continue
            if avg_bbox_area_range is not None:
                min_area, max_area = avg_bbox_area_range
                if not (min_area <= avg_bbox_area <= max_area):
                    continue
            indices.append(idx)
        return indices

    def get_subset_by_bbox(
        self,
        bbox_count_range: tuple[int, int] | None = None,
        avg_bbox_area_range: tuple[float, float] | None = None,
        categories: list[str] | None = None,
    ) -> SubDetectionDataset:
        selected_categories = (
            self.get_categories() if categories is None else categories
        )
        category_indices = {
            category: self.get_bbox_indices_filtered(
                category=category,
                bbox_count_range=bbox_count_range,
                avg_bbox_area_range=avg_bbox_area_range,
            )
            for category in selected_categories
        }
        return SubDetectionDataset(self, category_indices)

    def get_bbox_meta_filtered(
        self,
        category: str,
        bbox_count_range: tuple[int, int] | None = None,
        avg_bbox_area_range: tuple[float, float] | None = None,
    ) -> Dataset[MetaSample]:
        meta = self.get_meta(category)
        indices = self.get_bbox_indices_filtered(
            category=category,
            bbox_count_range=bbox_count_range,
            avg_bbox_area_range=avg_bbox_area_range,
        )
        return DatasetInline(
            len(indices),
            lambda idx: meta[indices[idx]],
        )

    @staticmethod
    def _histogram(values: list[float], bins: list[float]) -> list[int]:
        counts = [0 for _ in range(len(bins) - 1)]
        if len(counts) == 0:
            return counts
        for value in values:
            for i in range(len(counts)):
                left = bins[i]
                right = bins[i + 1]
                is_last = i == len(counts) - 1
                if (left <= value < right) or (is_last and left <= value <= right):
                    counts[i] += 1
                    break
        return counts

    @staticmethod
    def _ratio(value: int, total: int) -> float:
        if total <= 0:
            return 0.0
        return float(value / total)

    def get_category_bbox_distribution(
        self,
        category: str,
        area_bins: list[float] | None = None,
        count_groups: dict[str, tuple[int, int]] | None = None,
    ) -> dict[str, Any]:
        area_bins = area_bins or self.default_area_bins
        count_groups = count_groups or self.default_count_groups

        meta = self.get_meta(category)

        total_samples = len(meta)
        sample_bbox_counts: list[int] = []
        positive_sample_avg_areas: list[float] = []
        all_box_areas: list[float] = []
        positive_samples = 0

        for sample in meta:
            sample = cast(Any, sample)
            bbox_count, avg_bbox_area = self.summarize_bboxes(sample.bboxes)
            sample_bbox_counts.append(bbox_count)
            if bbox_count > 0:
                positive_samples += 1
                positive_sample_avg_areas.append(avg_bbox_area)
                all_box_areas.extend([self.bbox_area(box) for box in sample.bboxes])

        negative_samples = total_samples - positive_samples

        area_sample_counts = self._histogram(positive_sample_avg_areas, area_bins)
        area_box_counts = self._histogram(all_box_areas, area_bins)

        avg_bbox_area_distribution: list[dict[str, Any]] = []
        bbox_area_distribution: list[dict[str, Any]] = []
        for i, count in enumerate(area_sample_counts):
            left, right = area_bins[i], area_bins[i + 1]
            avg_bbox_area_distribution.append(
                {
                    "range": [left, right],
                    "count": count,
                    "ratio": self._ratio(count, positive_samples),
                }
            )
        for i, count in enumerate(area_box_counts):
            left, right = area_bins[i], area_bins[i + 1]
            bbox_area_distribution.append(
                {
                    "range": [left, right],
                    "count": count,
                    "ratio": self._ratio(count, len(all_box_areas)),
                }
            )

        count_hist: dict[str, int] = {}
        for bbox_count in sample_bbox_counts:
            key = str(bbox_count)
            count_hist[key] = count_hist.get(key, 0) + 1

        bbox_count_distribution: list[dict[str, Any]] = []
        for key in sorted(count_hist.keys(), key=lambda x: int(x)):
            value = count_hist[key]
            bbox_count_distribution.append(
                {
                    "bbox_count": int(key),
                    "count": value,
                    "ratio": self._ratio(value, total_samples),
                }
            )

        positive_counts = [value for value in sample_bbox_counts if value > 0]
        bbox_count_group_distribution: list[dict[str, Any]] = []
        for name, (min_count, max_count) in count_groups.items():
            count = sum(min_count <= value <= max_count for value in positive_counts)
            bbox_count_group_distribution.append(
                {
                    "name": name,
                    "range": [min_count, max_count],
                    "count": int(count),
                    "ratio": self._ratio(int(count), len(positive_counts)),
                }
            )

        return {
            "category": category,
            "total_samples": total_samples,
            "positive_samples": positive_samples,
            "negative_samples": negative_samples,
            "avg_bbox_area_distribution": avg_bbox_area_distribution,
            "bbox_area_distribution": bbox_area_distribution,
            "bbox_count_distribution": bbox_count_distribution,
            "bbox_count_group_distribution": bbox_count_group_distribution,
        }

    def get_dataset_bbox_distribution(
        self,
        area_bins: list[float] | None = None,
        count_groups: dict[str, tuple[int, int]] | None = None,
    ) -> dict[str, Any]:
        area_bins = area_bins or self.default_area_bins
        count_groups = count_groups or self.default_count_groups
        categories: dict[str, Any] = {}
        for category in self.get_categories():
            categories[category] = self.get_category_bbox_distribution(
                category=category,
                area_bins=area_bins,
                count_groups=count_groups,
            )
        return {
            "dataset_name": self.get_name(),
            "area_bins": area_bins,
            "count_groups": {
                name: [value[0], value[1]] for name, value in count_groups.items()
            },
            "categories": categories,
        }

    def generate_bbox_views(
        self,
        category: str,
        batch_size: int = 16,
        only_with_bbox: bool = True,
        resize: int = 256,
    ) -> None:
        meta = self.get_meta(category)
        output_dir = self.bbox_view_dir / self.get_name() / category
        output_dir.mkdir(parents=True, exist_ok=True)

        batch_images: list[Image] = []
        batch_id = 0
        for sample in meta:
            sample = cast(Any, sample)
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
            print(
                f"Mask {mask_path} has {num_labels - 1} connected components, applying morphological closing."
            )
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
            print(
                f"After morphological closing, {num_labels - 1} connected components remain in mask: {mask_path}"
            )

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

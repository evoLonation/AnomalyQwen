from typing import Any, cast

from data.base import Dataset, DatasetInline
from data.detection_dataset import DetectionDataset, MetaInfo, MetaSample, TensorSample
from data.transform import Transform


class SubDetectionDataset(DetectionDataset):
    def __init__(
        self,
        base_dataset: DetectionDataset,
        category_indices: dict[str, list[int]],
    ):
        self._base_dataset = base_dataset
        self._category_indices = {
            category: list(indices)
            for category, indices in category_indices.items()
            if len(indices) > 0
        }

        data_dir = base_dataset.get_data_dir()
        subset_meta = {
            category: DatasetInline(
                len(indices),
                lambda idx, category=category, indices=indices: base_dataset.get_meta(category)[
                    indices[idx]
                ],
            )
            for category, indices in self._category_indices.items()
        }
        subset_meta = cast(dict[str, Dataset[MetaSample]], subset_meta)
        super().__init__(
            name=base_dataset.get_name(),
            meta_info=MetaInfo(data_dir=data_dir, category_datas=subset_meta),
        )

    def __getattribute__(self, name: str) -> Any:
        try:
            return object.__getattribute__(self, name)
        except AttributeError:
            return self._base_dataset.__getattribute__(name)

    def get_tensor(self, category: str, transform: Transform) -> Dataset[TensorSample]:
        base_tensor = self._base_dataset.get_tensor(category, transform)
        indices = self._category_indices[category]
        return DatasetInline(
            len(indices),
            lambda idx: base_tensor[indices[idx]],
        )

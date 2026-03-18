import torch
from common import repro
from common.utils import string_to_seed
from data.base import Dataset, DatasetInline
from data.detection_dataset import DetectionDataset, MetaInfo, TensorSample
from data.utils import Transform


class RandomSubset(DetectionDataset):
    def __init__(self, base_dataset: DetectionDataset, sample_rate: float):
        self._base_dataset = base_dataset
        self._sample_rate = sample_rate
        self._seed = repro.get_global_seed()
        categories = base_dataset.get_categories()
        self._indices_by_category: dict[str, list[int]] = {}
        for category in categories:
            total = base_dataset.get_data_size(category)
            count = max(1, int(total * sample_rate))
            count = min(total, count)
            generator = torch.Generator().manual_seed(
                self._seed + string_to_seed(category)
            )
            perm = torch.randperm(total, generator=generator).tolist()
            indices = perm[:count]
            indices = sorted(indices)
            self._indices_by_category[category] = indices

        name = f"{base_dataset.get_name()}(subset{sample_rate})"
        if self._base_dataset.has_meta():
            metas = base_dataset.get_meta_info()
            selected_metas = {}
            for category in categories:
                indices = self._indices_by_category[category]
                datas = metas.category_datas[category]
                selected_metas[category] = DatasetInline(
                    len(indices),
                    lambda i, indices=indices, datas=datas: datas[indices[i]],
                )
            super().__init__(
                name=name, meta_info=MetaInfo(metas.data_dir, selected_metas)
            )
        else:
            super().__init__(name, categories=categories)

    def get_tensor(self, category: str, transform: Transform) -> Dataset[TensorSample]:
        indices = self._indices_by_category[category]
        base_tensor = self._base_dataset.get_tensor(category, transform)
        return DatasetInline(
            len(indices),
            lambda i, indices=indices, base_tensor=base_tensor: (
                base_tensor[indices[i]]
            ),
        )

    def get_data_size(self, category: str) -> int:
        return len(self._indices_by_category[category])

    def get_labels(self, category: str) -> Dataset[bool]:
        indices = self._indices_by_category[category]
        base_labels = self._base_dataset.get_labels(category)
        return DatasetInline(
            len(indices),
            lambda i, indices=indices, base_labels=base_labels: base_labels[indices[i]],
        )

    def get_anomaly_types(self, category: str) -> Dataset[str | None]:
        indices = self._indices_by_category[category]
        base_anomaly_types = self._base_dataset.get_anomaly_types(category)
        return DatasetInline(
            len(indices),
            lambda i, indices=indices, base_anomaly_types=base_anomaly_types: (
                base_anomaly_types[indices[i]]
            ),
        )

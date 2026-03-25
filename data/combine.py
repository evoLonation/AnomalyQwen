from data.base import Dataset
from data.detection_dataset import DetectionDataset
from data.transform import Transform


class CombinedDataset(DetectionDataset):
    def __init__(self, datasets: list[DetectionDataset]):
        self.datasets = datasets
        self.category_to_dataset: dict[str, DetectionDataset] = {}
        categories: list[str] = []
        for dataset in datasets:
            for category in dataset.get_categories():
                if category in self.category_to_dataset:
                    raise ValueError(f"Duplicate category: {category}")
                self.category_to_dataset[category] = dataset
                categories.append(category)
        name = "+".join([dataset.get_name() for dataset in datasets])
        super().__init__(name, categories=categories)

    def get_tensor(self, category: str, transform: Transform):
        return self.category_to_dataset[category].get_tensor(category, transform)

    def get_data_size(self, category: str) -> int:
        return self.category_to_dataset[category].get_data_size(category)

    def get_labels(self, category: str) -> Dataset[bool]:
        return self.category_to_dataset[category].get_labels(category)

    def get_anomaly_types(self, category: str) -> Dataset[str | None]:
        return self.category_to_dataset[category].get_anomaly_types(category)

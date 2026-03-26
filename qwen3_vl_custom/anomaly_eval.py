from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.detection_dataset import DetectionDataset, TensorSample, TensorSampleBatch
from qwen3_vl_custom.detector import TensorDetector
from qwen3_vl_custom.metrics import (
    BaseMetricsCalculator,
    DetectionGroundTruth,
    DetectionMetrics,
)


def evaluate_namer(
    detector: TensorDetector,
    dataset: DetectionDataset,
    batch_size: int,
):
    name = ""
    name += f"b{batch_size}"
    name += "_" + detector.get_name()
    name += "_" + dataset.get_name()
    return name


def get_metrics_average(metrics: dict[str, DetectionMetrics]) -> DetectionMetrics:
    avg_metrics = {}
    for datafield in DetectionMetrics.__dataclass_fields__.keys():
        avg_metrics[datafield] = np.mean(
            [getattr(m, datafield) for m in metrics.values()]
        ).item()
    avg_metrics = DetectionMetrics(**avg_metrics)
    return avg_metrics


def save_metrics_to_csv(metrics: dict[str, DetectionMetrics], output_path: Path):
    table = pd.DataFrame(
        columns=[x for x in DetectionMetrics.__dataclass_fields__.keys()]
    )
    for category, metric in metrics.items():
        table.loc[category] = [getattr(metric, col) for col in table.columns]
    table.loc["Average"] = [
        getattr(get_metrics_average(metrics), col) for col in table.columns
    ]
    table.to_csv(output_path)


def anomaly_detection(
    path: Path,
    detector: TensorDetector,
    dataset: DetectionDataset,
    categories: list[str] | None = None,
    batch_size: int = 1,
    num_workers: int = 4,
    namer: Callable[[TensorDetector, DetectionDataset, int], str] = evaluate_namer,
):
    print(
        f"Evaluating detector {detector.get_name()} on dataset "
        f"{dataset.get_name()}..."
    )

    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
    metrics_output_path = path / f"{namer(detector, dataset, batch_size)}_metrics.csv"

    if categories is None:
        categories = list(dataset.get_categories())

    category_metrics: dict[str, DetectionMetrics] = {}
    for category in categories:
        datas = dataset[category]
        dataloader = DataLoader(
            datas,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            collate_fn=TensorSample.collate_fn,
            pin_memory=True,
        )

        metrics_calculator = BaseMetricsCalculator(device=torch.device("cuda"))

        for batch in tqdm(dataloader, desc=f"Evaluating category {category}"):
            batch: TensorSampleBatch
            batch = batch.mixin()
            result = detector(batch.images, category)

            ground_truth = DetectionGroundTruth(
                true_labels=batch.labels.bool(),
                true_masks=batch.masks.bool(),
            )
            metrics_calculator.update(result, ground_truth)

        category_metrics[category] = metrics_calculator.compute()

    save_metrics_to_csv(category_metrics, metrics_output_path)
    avg_metrics = get_metrics_average(category_metrics)
    print(f"Average metrics : {avg_metrics}")
    return category_metrics, avg_metrics

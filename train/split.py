import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import typer

from data.base import DatasetInline
from data.detection_dataset import DetectionDataset
from data.utils import get_dataset_by_name, parse_categories


@dataclass
class DatasetGroupSplit:
    dataset: str
    seed: int
    group_rates: list[float]
    categories: dict[str, list[list[int]]]


def split_detection_dataset(
    dataset: DetectionDataset,
    group_rates: list[float],
    seed: int,
    categories: list[str] | None = None,
) -> DatasetGroupSplit:
    if abs(sum(group_rates) - 1.0) > 1e-8:
        raise ValueError("group_rates must sum to 1")

    rng = random.Random(seed)
    selected_categories = categories if categories is not None else dataset.get_categories()

    category_groups: dict[str, list[list[int]]] = {}
    for category in selected_categories:
        total = len(dataset.get_meta(category))
        shuffled = list(range(total))
        rng.shuffle(shuffled)

        raw_counts = [total * rate for rate in group_rates]
        counts = [int(x) for x in raw_counts]
        remain = total - sum(counts)
        fractions = sorted(
            [(raw_counts[i] - counts[i], i) for i in range(len(group_rates))],
            key=lambda x: (-x[0], x[1]),
        )
        for i in range(remain):
            counts[fractions[i][1]] += 1

        groups: list[list[int]] = []
        start = 0
        for count in counts:
            end = start + count
            groups.append(shuffled[start:end])
            start = end
        category_groups[category] = groups

    return DatasetGroupSplit(
        dataset=dataset.get_name(),
        seed=seed,
        group_rates=group_rates,
        categories=category_groups,
    )


def save_group_split(split: DatasetGroupSplit, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": split.dataset,
        "seed": split.seed,
        "group_rates": split.group_rates,
        "categories": split.categories,
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_group_split(split_json_path: Path) -> DatasetGroupSplit:
    with split_json_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return DatasetGroupSplit(
        dataset=str(payload["dataset"]),
        seed=int(payload["seed"]),
        group_rates=[float(x) for x in payload["group_rates"]],
        categories={
            str(category): [[int(v) for v in group] for group in groups]
            for category, groups in payload["categories"].items()
        },
    )


def get_group_indices(
    split_json_dir: Path,
    dataset_name: str,
    group_id: int,
) -> dict[str, list[int]]:
    split = load_group_split(split_json_dir / f"{dataset_name}.json")
    return {category: groups[group_id] for category, groups in split.categories.items()}


def filter_detection_dataset_by_group(
    dataset: DetectionDataset,
    split_json_dir: Path,
    group_id: int,
) -> DetectionDataset:
    split = load_group_split(split_json_dir / f"{dataset.get_name()}.json")
    selected_categories = [
        category for category in dataset.get_categories() if category in split.categories
    ]
    dataset.filter_categories(selected_categories)

    meta_info = dataset.get_meta_info()
    for category in selected_categories:
        base_meta = meta_info.category_datas[category]
        indices = split.categories[category][group_id]
        meta_info.category_datas[category] = DatasetInline(
            len(indices),
            lambda idx, base_meta=base_meta, indices=indices: base_meta[indices[idx]],
        )
    return dataset


def load_qa_items_from_dir(
    json_dir: Path,
    dataset_name: str,
) -> list[dict[str, Any]]:
    json_path = json_dir / f"localization_{dataset_name}.json"
    with json_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def filter_qa_items_by_group(
    items: list[dict[str, Any]],
    split_json_dir: Path,
    dataset_name: str,
    group_id: int,
) -> list[dict[str, Any]]:
    indices_by_category = get_group_indices(split_json_dir, dataset_name, group_id)
    category_to_index_set = {
        category: set(indices) for category, indices in indices_by_category.items()
    }
    return [
        item
        for item in items
        if str(item["category"]) in category_to_index_set
        and int(item["sample_idx"]) in category_to_index_set[str(item["category"])]
    ]


def load_and_filter_qa_items_by_group(
    json_dir: Path,
    split_json_dir: Path,
    dataset_name: str,
    group_id: int,
) -> list[dict[str, Any]]:
    items = load_qa_items_from_dir(json_dir, dataset_name)
    return filter_qa_items_by_group(items, split_json_dir, dataset_name, group_id)


app = typer.Typer(pretty_exceptions_enable=False)


@app.command()
def build_split(
    dataset: str = "mvtecad",
    split_dir: str = "output/splits",
    group_rates: str = "0.3,0.7",
    seed: int = 42,
    categories: str = "",
):
    base_dataset = get_dataset_by_name(dataset)
    selected_categories = parse_categories(categories)
    if selected_categories is not None:
        base_dataset.filter_categories(selected_categories)

    rates = [float(x.strip()) for x in group_rates.split(",") if x.strip()]
    split = split_detection_dataset(
        dataset=base_dataset,
        group_rates=rates,
        seed=seed,
        categories=selected_categories,
    )

    split_dir_path = Path(split_dir)
    split_dir_path.mkdir(parents=True, exist_ok=True)
    output_path = split_dir_path / f"{base_dataset.get_name()}.json"
    save_group_split(split, output_path)
    print(f"saved split to {output_path}")


if __name__ == "__main__":
    app()

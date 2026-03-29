import json
import random
from pathlib import Path

import typer

from data.bbox_dataset import BBoxDataset
from data.utils import get_dataset_by_name, parse_categories

LOCALIZATION_PROMPTS = [
    "Locate all anomaly regions. Return JSON only, format: {'bboxes': [[x1,y1,x2,y2], ...]}.",
    "Find every defect area and output JSON only as {'bboxes': [[x1,y1,x2,y2], ...]}.",
    "Please output anomaly boxes in strict JSON: {'bboxes': [[x1,y1,x2,y2], ...]}.",
    "Detect all visible defects and reply with JSON only: {'bboxes': [[x1,y1,x2,y2], ...]}.",
    "Mark each abnormal region and return only {'bboxes': [[x1,y1,x2,y2], ...]} as JSON.",
    "Identify all anomaly areas; output must be JSON only in {'bboxes': [[x1,y1,x2,y2], ...]}.",
    "Localize every defect and answer strictly with {'bboxes': [[x1,y1,x2,y2], ...]}.",
    "Return all defect boxes in JSON only: {'bboxes': [[x1,y1,x2,y2], ...]}.",
    "Find all anomalous parts and output JSON only using {'bboxes': [[x1,y1,x2,y2], ...]}.",
    "Please localize anomalies and respond only with {'bboxes': [[x1,y1,x2,y2], ...]} in JSON.",
    "Provide bounding boxes for every anomaly; format must be {'bboxes': [[x1,y1,x2,y2], ...]}.",
    "Output defect localization in strict JSON: {'bboxes': [[x1,y1,x2,y2], ...]}.",
]


def _normalize_image_value(image_path: Path, data_root: Path) -> str:
    try:
        return image_path.relative_to(data_root).as_posix()
    except ValueError:
        return image_path.as_posix()


def _sample_key(dataset_name: str, category: str, image_value: str) -> str:
    return f"{dataset_name.lower()}::{category}::{image_value}"


def _to_qwen_box(box: tuple[float, float, float, float]) -> list[int]:
    x1, y1, x2, y2 = box
    return [
        int(round(max(0.0, min(1.0, float(x1))) * 1000.0)),
        int(round(max(0.0, min(1.0, float(y1))) * 1000.0)),
        int(round(max(0.0, min(1.0, float(x2))) * 1000.0)),
        int(round(max(0.0, min(1.0, float(y2))) * 1000.0)),
    ]


def _format_qwen_answer(bboxes: list[tuple[float, float, float, float]]) -> str:
    payload = {"bboxes": [_to_qwen_box(box) for box in bboxes]}
    content = json.dumps(payload, ensure_ascii=False, indent=2)
    return f"```json\n{content}\n```"


def build_items(
    dataset_name: str,
    categories: str,
    per_category_limit: int,
    seed: int,
    data_root: Path,
    rebuild_bbox_cache: bool,
) -> list[dict]:
    rng = random.Random(seed)
    base_dataset = get_dataset_by_name(dataset_name)
    selected_categories = parse_categories(categories)
    if selected_categories is not None:
        base_dataset.filter_categories(selected_categories)

    bbox_dataset = BBoxDataset(base_dataset, rebuild_cache=rebuild_bbox_cache)

    items: list[dict] = []
    for category in base_dataset.get_categories():
        meta = bbox_dataset.get_bbox_meta(category)
        total = len(meta)
        indices = list(range(total))
        if per_category_limit > 0 and total > per_category_limit:
            indices = rng.sample(indices, per_category_limit)

        for idx in indices:
            sample = meta[idx]
            image_path = Path(sample.image_path)
            image_value = _normalize_image_value(image_path, data_root)
            sample_key = _sample_key(dataset_name, category, image_value)
            prompt = LOCALIZATION_PROMPTS[rng.randrange(len(LOCALIZATION_PROMPTS))]
            answer = _format_qwen_answer(sample.bboxes)

            items.append(
                {
                    "image": image_value,
                    "sample_type": "complex",
                    "dataset": dataset_name,
                    "category": category,
                    "label": bool(sample.label),
                    "sample_key": sample_key,
                    "conversations": [
                        {"from": "human", "value": f"<image>\n{prompt}"},
                        {"from": "gpt", "value": answer},
                    ],
                }
            )

    return items


app = typer.Typer(pretty_exceptions_enable=False)


@app.command()
def main(
    dataset: str = "mvtecad",
    output: str = "localization_mvtecad.json",
    categories: str = "",
    per_category_limit: int = 0,
    seed: int = 42,
    data_root: str = "/root/zhaozy",
    rebuild_bbox_cache: bool = False,
):
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    items = build_items(
        dataset_name=dataset,
        categories=categories,
        per_category_limit=per_category_limit,
        seed=seed,
        data_root=Path(data_root),
        rebuild_bbox_cache=rebuild_bbox_cache,
    )

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)

    print(f"saved {len(items)} samples to {output_path}")


if __name__ == "__main__":
    app()

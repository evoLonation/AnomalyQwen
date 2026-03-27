import argparse
import json
import random
from pathlib import Path

from data.utils import get_dataset_by_name, parse_categories

DEFAULT_DETECTION_PROMPTS = [
    "Are there any visible anomalies in this image? Please answer Yes or No first.",
    "Does this sample contain a defect? Answer with Yes or No.",
    "Is this image abnormal? Start your answer with Yes or No.",
]


def build_items(
    dataset_name: str,
    categories: str,
    per_category_limit: int,
    seed: int,
    data_root: Path,
):
    rng = random.Random(seed)
    dataset = get_dataset_by_name(dataset_name)
    selected_categories = parse_categories(categories)
    if selected_categories is not None:
        dataset.filter_categories(selected_categories)

    items = []
    for category in dataset.get_categories():
        meta = dataset.get_meta(category)
        total = len(meta)
        indices = list(range(total))
        if per_category_limit > 0 and total > per_category_limit:
            indices = rng.sample(indices, per_category_limit)

        for idx in indices:
            sample = meta[idx]
            image_path = Path(sample.image_path)
            try:
                image_value = image_path.relative_to(data_root).as_posix()
            except ValueError:
                image_value = image_path.as_posix()

            prompt = DEFAULT_DETECTION_PROMPTS[rng.randrange(len(DEFAULT_DETECTION_PROMPTS))]
            answer = "Yes." if bool(sample.label) else "No."

            items.append(
                {
                    "image": image_value,
                    "sample_type": "simple",
                    "dataset": dataset_name,
                    "category": category,
                    "label": bool(sample.label),
                    "conversations": [
                        {"from": "human", "value": f"<image>\n{prompt}"},
                        {"from": "gpt", "value": answer},
                    ],
                }
            )

    return items

import typer

app = typer.Typer(pretty_exceptions_enable=False)

@app.command()
def main(
    dataset: str = "mvtecad",
    output: str = "simple_qa_mvtecad.json",
    categories: str = "",
    per_category_limit: int = 0,
    seed: int = 42,
    data_root: str = "/root/zhaozy",
):
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    items = build_items(
        dataset_name=dataset,
        categories=categories,
        per_category_limit=per_category_limit,
        seed=seed,
        data_root=Path(data_root),
    )

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)

    print(f"saved {len(items)} samples to {output_path}")


if __name__ == "__main__":
    # app()
    main(dataset="mvtecad", output="/root/zhaozy/AnomalyOV_data/jsons/simple_mvtecad_qa.json")
    main(dataset="realiad", output="/root/zhaozy/AnomalyOV_data/jsons/simple_realiad_qa.json", per_category_limit=200)

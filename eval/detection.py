from dataclasses import dataclass
import json
import random
from pathlib import Path
from typing import Any

import typer
from tqdm import tqdm

from data.utils import get_dataset_by_name, parse_categories
from eval.common import (
    JsonlAppendCache,
    ensure_result_dir,
    load_model_and_processor,
    yes_no_from_text,
)
from common.generate import generate_one

DEFAULT_DETECTION_PROMPTS = [
    "Are there any visible anomalies in this image? Please answer Yes or No first.",
    "Does this sample contain a defect? Answer with Yes or No.",
    "Is this image abnormal? Start your answer with Yes or No.",
]


@dataclass
class BinaryCounts:
    tp: int = 0
    tn: int = 0
    fp: int = 0
    fn: int = 0
    total: int = 0


class MetricsCalculator:
    def __init__(self):
        self._counts = BinaryCounts()
        self._sample_outputs: list[dict[str, Any]] = []

    def update(self, label: bool, pred: bool):
        cnt = self._counts
        cnt.total += 1
        if pred and label:
            cnt.tp += 1
            confusion = "tp"
        elif pred and (not label):
            cnt.fp += 1
            confusion = "fp"
        elif (not pred) and label:
            cnt.fn += 1
            confusion = "fn"
        else:
            cnt.tn += 1
            confusion = "tn"

        self._sample_outputs.append(
            {
                "label": label,
                "pred": pred,
                "correct": pred == label,
                "confusion": confusion,
            }
        )

    @staticmethod
    def _metric_from_counts(counts: BinaryCounts) -> dict[str, float | int | None]:
        tp, tn, fp, fn = counts.tp, counts.tn, counts.fp, counts.fn
        total = counts.total
        precision = tp / (tp + fp) if (tp + fp) else None
        recall = tp / (tp + fn) if (tp + fn) else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and (precision + recall) > 0
            else None
        )
        acc = (tp + tn) / total if total else None
        return {
            "samples": total,
            "accuracy": acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
        }

    def save(self, result_dir: Path, dataset: str, seed: int) -> None:
        avg = self._metric_from_counts(self._counts)
        with open(
            result_dir / "detection_predictions.json", "w", encoding="utf-8"
        ) as f:
            json.dump(self._sample_outputs, f, ensure_ascii=False, indent=2)

        summary = {
            "task": "detection",
            "dataset": dataset,
            "seed": seed,
            "n_samples": self._counts.total,
            "avg": avg,
        }
        with open(result_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        return


app = typer.Typer(help="Detection evaluator.", pretty_exceptions_enable=False)


@app.command()
def main(
    name: str = "detection",
    model_path: str = "Qwen/Qwen3-VL-4B-Instruct",
    dataset: str = "visa",  # mvtecad|visa|realiad|realiad_angle|mvtec_loco|mpdd|btad|3cad
    categories: str = "",
    seed: int = 42,
    max_new_tokens: int = 64,
    limit: int = 0,  # 0 means all samples
    bf16: bool = False,
    anomaly: bool = False,
):
    result_dir = ensure_result_dir(name)
    cache = JsonlAppendCache(result_dir / "cache.jsonl")

    prompts = DEFAULT_DETECTION_PROMPTS
    rng = random.Random(seed)

    base_dataset = get_dataset_by_name(dataset)
    selected_categories = parse_categories(categories)
    if selected_categories is not None:
        base_dataset.filter_categories(selected_categories)

    model, processor, device = load_model_and_processor(model_path, bf16, anomaly=anomaly)

    metrics = MetricsCalculator()
    global_seen = 0

    for category in base_dataset.get_categories():
        meta = base_dataset.get_meta(category)
        for idx in tqdm(range(len(meta)), desc=f"Detection/{category}"):
            if limit > 0 and global_seen >= limit:
                break

            sample = meta[idx]
            prompt = prompts[rng.randrange(len(prompts))]
            image_path = Path(sample.image_path)

            cache_record = cache.get_or_run_record(
                infer_fn=lambda ip=image_path, qq=prompt: {
                    "conversation": [
                        {
                            "input": qq,
                            "output": generate_one(
                                model,
                                processor,
                                ip,
                                qq,
                                max_new_tokens,
                                device,
                                anomaly=anomaly,
                            ),
                        }
                    ]
                },
            )
            conversation = cache_record["conversation"]
            first_turn = conversation[0]
            resp = str(first_turn["output"])

            pred = yes_no_from_text(resp)
            if pred is None:
                raise ValueError("Model output cannot be parsed into yes/no")

            gt = bool(sample.label)
            metrics.update(gt, pred)
            global_seen += 1

        if limit > 0 and global_seen >= limit:
            break

    metrics.save(result_dir, dataset, seed)


if __name__ == "__main__":
    app()

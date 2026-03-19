#!/usr/bin/env python3
from dataclasses import dataclass
import json
import random
from pathlib import Path
import sys
from typing import Any, Optional

import typer
from tqdm import tqdm

from eval.common import (
    JsonlAppendCache,
    ensure_result_dir,
    generate_one,
    get_dataset_by_name,
    load_model_and_processor,
    load_prompts,
    parse_categories,
    write_csv,
    yes_no_from_text,
)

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
    parsed: int = 0
    total: int = 0


def metric_from_counts(counts: BinaryCounts) -> dict[str, float | int | None]:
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
    parsed_rate = counts.parsed / total if total else None
    return {
        "samples": total,
        "parsed_rate": parsed_rate,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


app = typer.Typer(help="Detection evaluator.", pretty_exceptions_enable=False)


@app.command()
def main(
    model_path: Path = typer.Option(..., exists=True, file_okay=False),
    dataset: str = typer.Option(
        ..., help="mvtecad|visa|realiad|realiad_angle|mvtec_loco|mpdd|btad|3cad"
    ),
    name: str = typer.Option("detection_eval"),
    categories: str = typer.Option(
        "", help="comma-separated categories, empty means all"
    ),
    seed: int = typer.Option(42),
    prompt_file: Path | None = typer.Option(None, exists=True),
    max_new_tokens: int = typer.Option(64),
    limit: int = typer.Option(0, help="0 means all samples"),
    bf16: bool = typer.Option(False),
):
    result_dir = ensure_result_dir(name)
    cache = JsonlAppendCache(result_dir / "cache.json")

    prompts = load_prompts(prompt_file, DEFAULT_DETECTION_PROMPTS)
    rng = random.Random(seed)

    base_dataset = get_dataset_by_name(dataset)
    selected_categories = parse_categories(categories)
    if selected_categories is not None:
        base_dataset.filter_categories(selected_categories)

    model, processor, device = load_model_and_processor(model_path, bf16)

    per_category_counts: dict[str, BinaryCounts] = {
        c: BinaryCounts() for c in base_dataset.get_categories()
    }

    sample_outputs: list[dict[str, Any]] = []
    global_seen = 0

    for category in base_dataset.get_categories():
        meta = base_dataset.get_meta(category)
        for idx in tqdm(range(len(meta)), desc=f"Detection/{category}"):
            if limit > 0 and global_seen >= limit:
                break

            sample = meta[idx]
            prompt = prompts[rng.randrange(len(prompts))]
            image_path = Path(sample.image_path)

            resp = cache.get_or_run(
                eval_name=name,
                task="detection",
                sample_index=global_seen,
                category=category,
                question=prompt,
                infer_fn=lambda ip=image_path, qq=prompt: generate_one(
                    model, processor, ip, qq, max_new_tokens, device
                ),
            )

            pred = yes_no_from_text(resp)
            gt = bool(sample.label)
            cnt = per_category_counts[category]
            cnt.total += 1
            if pred is not None:
                cnt.parsed += 1
                if pred and gt:
                    cnt.tp += 1
                elif pred and not gt:
                    cnt.fp += 1
                elif (not pred) and gt:
                    cnt.fn += 1
                else:
                    cnt.tn += 1

            sample_outputs.append(
                {
                    "global_index": global_seen,
                    "category": category,
                    "image_path": sample.image_path,
                    "question": prompt,
                    "answer": resp,
                    "pred": pred,
                    "gt": gt,
                }
            )
            global_seen += 1

        if limit > 0 and global_seen >= limit:
            break

    rows: list[dict[str, Any]] = []
    total_counts = BinaryCounts()
    for category in base_dataset.get_categories():
        cnt = per_category_counts[category]
        m = metric_from_counts(cnt)
        row: dict[str, Any] = {"category": category}
        row.update(m)
        rows.append(row)

        total_counts.tp += cnt.tp
        total_counts.tn += cnt.tn
        total_counts.fp += cnt.fp
        total_counts.fn += cnt.fn
        total_counts.parsed += cnt.parsed
        total_counts.total += cnt.total

    avg = metric_from_counts(total_counts)
    avg_row: dict[str, Any] = {"category": "__avg__"}
    avg_row.update(avg)
    rows.append(avg_row)

    fieldnames = [
        "category",
        "samples",
        "parsed_rate",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "tp",
        "tn",
        "fp",
        "fn",
    ]
    write_csv(result_dir / "detection_metrics.csv", rows, fieldnames)

    with open(result_dir / "detection_predictions.json", "w", encoding="utf-8") as f:
        json.dump(sample_outputs, f, ensure_ascii=False, indent=2)

    with open(result_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "task": "detection",
                "dataset": dataset,
                "seed": seed,
                "n_samples": global_seen,
                "avg": avg,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(json.dumps(avg_row, ensure_ascii=False, indent=2))
    print(f"Saved to: {result_dir}")


if __name__ == "__main__":
    app()

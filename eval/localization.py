#!/usr/bin/env python3
from dataclasses import dataclass
import json
import random
from pathlib import Path
import sys
from typing import Any, Optional

import typer
from tqdm import tqdm

from data.bbox_dataset import BBoxDataset

from eval.common import (
    JsonlAppendCache,
    ensure_result_dir,
    generate_one,
    get_dataset_by_name,
    load_model_and_processor,
    load_prompts,
    match_boxes_at_threshold,
    parse_categories,
    parse_json_bboxes,
    write_csv,
)
DEFAULT_LOCALIZATION_PROMPTS = [
    "Locate all anomaly regions. Return JSON only, format: {'bboxes': [[x1,y1,x2,y2], ...]}.",
    "Find every defect area and output JSON only as {'bboxes': [[x1,y1,x2,y2], ...]}.",
    "Please output anomaly boxes in strict JSON: {'bboxes': [[x1,y1,x2,y2], ...]}.",
]

@dataclass
class LocalizationCounts:
    samples: int = 0
    anomaly_samples: int = 0
    normal_samples: int = 0
    parsed: int = 0
    sample_hit_50: int = 0
    best_iou_sum: float = 0.0
    box_tp_50: int = 0
    box_fp_50: int = 0
    box_fn_50: int = 0
    normal_empty_pred: int = 0

def localization_metric_from_counts(
    counts: LocalizationCounts,
) -> dict[str, float | int | None]:
    box_precision = (
        counts.box_tp_50 / (counts.box_tp_50 + counts.box_fp_50)
        if (counts.box_tp_50 + counts.box_fp_50) > 0
        else None
    )
    box_recall = (
        counts.box_tp_50 / (counts.box_tp_50 + counts.box_fn_50)
        if (counts.box_tp_50 + counts.box_fn_50) > 0
        else None
    )
    box_f1 = (
        2 * box_precision * box_recall / (box_precision + box_recall)
        if box_precision is not None
        and box_recall is not None
        and (box_precision + box_recall) > 0
        else None
    )

    return {
        "samples": counts.samples,
        "anomaly_samples": counts.anomaly_samples,
        "normal_samples": counts.normal_samples,
        "parsed_rate": counts.parsed / counts.samples if counts.samples else None,
        "anomaly_hit_rate_iou50": (
            counts.sample_hit_50 / counts.anomaly_samples
            if counts.anomaly_samples > 0
            else None
        ),
        "anomaly_mean_best_iou": (
            counts.best_iou_sum / counts.anomaly_samples
            if counts.anomaly_samples > 0
            else None
        ),
        "box_precision_iou50": box_precision,
        "box_recall_iou50": box_recall,
        "box_f1_iou50": box_f1,
        "normal_empty_pred_rate": (
            counts.normal_empty_pred / counts.normal_samples
            if counts.normal_samples > 0
            else None
        ),
        "box_tp_iou50": counts.box_tp_50,
        "box_fp_iou50": counts.box_fp_50,
        "box_fn_iou50": counts.box_fn_50,
    }

app = typer.Typer(help="Localization evaluator.", pretty_exceptions_enable=False)


@app.command()
def main(
    model_path: Path = typer.Option(..., exists=True, file_okay=False),
    dataset: str = typer.Option(
        ..., help="mvtecad|visa|realiad|realiad_angle|mvtec_loco|mpdd|btad|3cad"
    ),
    name: str = typer.Option("localization_eval"),
    categories: str = typer.Option(
        "", help="comma-separated categories, empty means all"
    ),
    seed: int = typer.Option(42),
    prompt_file: Optional[Path] = typer.Option(None, exists=True),
    max_new_tokens: int = typer.Option(128),
    limit: int = typer.Option(0, help="0 means all samples"),
    iou_threshold: float = typer.Option(0.5),
    bf16: bool = typer.Option(False),
):
    result_dir = ensure_result_dir(name)
    cache = JsonlAppendCache(result_dir / "cache.json")

    prompts = load_prompts(prompt_file, DEFAULT_LOCALIZATION_PROMPTS)
    rng = random.Random(seed)

    base_dataset = get_dataset_by_name(dataset)
    selected_categories = parse_categories(categories)
    if selected_categories is not None:
        base_dataset.filter_categories(selected_categories)

    bbox_dataset = BBoxDataset(base_dataset)
    model, processor, device = load_model_and_processor(model_path, bf16)

    per_category_counts: dict[str, LocalizationCounts] = {
        c: LocalizationCounts() for c in base_dataset.get_categories()
    }

    sample_outputs: list[dict[str, Any]] = []
    global_seen = 0

    for category in base_dataset.get_categories():
        meta = bbox_dataset.get_bbox_meta(category)
        meta = [x for x in meta if x.label]
        meta = meta[:limit] if limit > 0 else meta

        for idx in tqdm(range(len(meta)), desc=f"Localization/{category}"):
            if limit > 0 and global_seen >= limit:
                break

            sample = meta[idx]
            gt_boxes = [list(map(float, box)) for box in sample.bboxes]
            prompt = prompts[rng.randrange(len(prompts))]
            image_path = Path(sample.image_path)

            resp = cache.get_or_run(
                eval_name=name,
                task="localization",
                sample_index=global_seen,
                category=category,
                question=prompt,
                infer_fn=lambda ip=image_path, qq=prompt: generate_one(
                    model, processor, ip, qq, max_new_tokens, device
                ),
            )

            pred_boxes = parse_json_bboxes(resp)
            cnt = per_category_counts[category]
            cnt.samples += 1
            if gt_boxes:
                cnt.anomaly_samples += 1
            else:
                cnt.normal_samples += 1

            if pred_boxes is not None:
                cnt.parsed += 1
            else:
                pred_boxes = []

            tp, fp, fn, best_iou = match_boxes_at_threshold(
                pred_boxes, gt_boxes, iou_threshold
            )
            cnt.box_tp_50 += tp
            cnt.box_fp_50 += fp
            cnt.box_fn_50 += fn

            if gt_boxes:
                cnt.best_iou_sum += best_iou
                if tp > 0:
                    cnt.sample_hit_50 += 1
            else:
                if len(pred_boxes) == 0:
                    cnt.normal_empty_pred += 1

            sample_outputs.append(
                {
                    "global_index": global_seen,
                    "category": category,
                    "image_path": sample.image_path,
                    "question": prompt,
                    "answer": resp,
                    "pred_bboxes": pred_boxes,
                    "gt_bboxes": gt_boxes,
                    "best_iou": best_iou,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                }
            )
            global_seen += 1

        if limit > 0 and global_seen >= limit:
            break

    rows: list[dict[str, Any]] = []
    total_counts = LocalizationCounts()
    for category in base_dataset.get_categories():
        cnt = per_category_counts[category]
        m = localization_metric_from_counts(cnt)
        row: dict[str, Any] = {"category": category}
        row.update(m)
        rows.append(row)

        total_counts.samples += cnt.samples
        total_counts.anomaly_samples += cnt.anomaly_samples
        total_counts.normal_samples += cnt.normal_samples
        total_counts.parsed += cnt.parsed
        total_counts.sample_hit_50 += cnt.sample_hit_50
        total_counts.best_iou_sum += cnt.best_iou_sum
        total_counts.box_tp_50 += cnt.box_tp_50
        total_counts.box_fp_50 += cnt.box_fp_50
        total_counts.box_fn_50 += cnt.box_fn_50
        total_counts.normal_empty_pred += cnt.normal_empty_pred

    avg = localization_metric_from_counts(total_counts)
    avg_row: dict[str, Any] = {"category": "__avg__"}
    avg_row.update(avg)
    rows.append(avg_row)

    fieldnames = [
        "category",
        "samples",
        "anomaly_samples",
        "normal_samples",
        "parsed_rate",
        "anomaly_hit_rate_iou50",
        "anomaly_mean_best_iou",
        "box_precision_iou50",
        "box_recall_iou50",
        "box_f1_iou50",
        "normal_empty_pred_rate",
        "box_tp_iou50",
        "box_fp_iou50",
        "box_fn_iou50",
    ]
    write_csv(result_dir / "localization_metrics.csv", rows, fieldnames)

    with open(result_dir / "localization_predictions.json", "w", encoding="utf-8") as f:
        json.dump(sample_outputs, f, ensure_ascii=False, indent=2)

    with open(result_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "task": "localization",
                "dataset": dataset,
                "seed": seed,
                "iou_threshold": iou_threshold,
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

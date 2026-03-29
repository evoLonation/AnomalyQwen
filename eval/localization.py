from dataclasses import dataclass
import json
import random
from pathlib import Path
from typing import Any

import typer
from tqdm import tqdm

from common.image import Image
from common.image_size import ImageSize
from common.image_tool import aggregate_images, draw_bbox
from common.localization import (
    match_boxes_at_threshold,
    parse_json_bboxes,
    DEFAULT_LOCALIZATION_PROMPTS,
)
from data.bbox_dataset import BBoxDataset

from data.utils import get_dataset_by_name, parse_categories
from eval.common import (
    JsonlAppendCache,
    ensure_result_dir,
    load_model_and_processor,
)
from common.generate import generate_one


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


class MetricsCalculator:
    def __init__(self, iou_threshold: float):
        self._counts = LocalizationCounts()
        self._samples: list[dict[str, Any]] = []
        self._iou_threshold = iou_threshold

    def update(
        self,
        sample_index: int,
        image_path: str,
        label: bool,
        pred_boxes: list[list[float]],
        gt_boxes: list[list[float]],
    ):
        cnt = self._counts
        cnt.samples += 1
        if label:
            cnt.anomaly_samples += 1
        else:
            cnt.normal_samples += 1

        cnt.parsed += 1

        tp, fp, fn, best_iou = match_boxes_at_threshold(
            pred_boxes,
            gt_boxes,
            self._iou_threshold,
        )
        cnt.box_tp_50 += tp
        cnt.box_fp_50 += fp
        cnt.box_fn_50 += fn

        if label:
            cnt.best_iou_sum += best_iou
            if tp > 0:
                cnt.sample_hit_50 += 1
        else:
            if len(pred_boxes) == 0:
                cnt.normal_empty_pred += 1

        self._samples.append(
            {
                "global_index": sample_index,
                "image_path": image_path,
                "gt": label,
                "pred_bboxes": pred_boxes,
                "gt_bboxes": gt_boxes,
                "best_iou": best_iou,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )

    @staticmethod
    def _metric_from_counts(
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

    def save(self, result_dir: Path, dataset: str, seed: int) -> None:
        merged = self._metric_from_counts(self._counts)
        with open(
            result_dir / "localization_predictions.json", "w", encoding="utf-8"
        ) as f:
            json.dump(self._samples, f, ensure_ascii=False, indent=2)

        summary = {
            "task": "localization",
            "dataset": dataset,
            "seed": seed,
            "n_samples": self._counts.samples,
            "metrics": merged,
        }
        with open(result_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        return

    def get_samples(self) -> list[dict[str, Any]]:
        return self._samples


def visualize_bbox(
    samples: list[dict[str, Any]],
    result_dir: Path,
    batch_size: int = 16,
    resize: int = 256,
):
    output_dir = result_dir / "localization_bbox_views"
    output_dir.mkdir(parents=True, exist_ok=True)

    batch_images: list[Image] = []
    batch_id = 0
    for sample in samples:
        image = Image.from_path(Path(sample["image_path"])).to_rgb()
        pred_bboxes = sample["pred_bboxes"]
        for bbox in pred_bboxes:
            image = draw_bbox(image, bbox)
        image = image.resize(ImageSize.square(resize))
        batch_images.append(image)

        if len(batch_images) == batch_size:
            aggregate_images(batch_images, cols=4).save(output_dir / f"{batch_id}.png")
            batch_id += 1
            batch_images = []

    if len(batch_images) > 0:
        aggregate_images(batch_images, cols=4).save(output_dir / f"{batch_id}.png")


def namer(model: str, dataset: str, suffix: str) -> str:
    name = f"localization_{model}_{dataset}"
    if suffix:
        name += f"_{suffix}"
    return name


app = typer.Typer(help="Localization evaluator.", pretty_exceptions_enable=False)


@app.command()
def main(
    model_name: str = "origin",
    model_path: str = "Qwen/Qwen3-VL-4B-Instruct",
    dataset: str = "visa",  # mvtecad|visa|realiad|realiad_angle|mvtec_loco|mpdd|btad|3cad
    categories: str = "",
    seed: int = 42,
    max_new_tokens: int = 128,
    limit: int = 0,  # 0 means all samples
    iou_threshold: float = 0.5,
    bf16: bool = False,
    anomaly: bool = False,
    visualize: bool = False,
    suffix: str = "",
):
    name = namer(model_name, dataset, suffix)
    result_dir = ensure_result_dir(name)
    cache = JsonlAppendCache(result_dir / "cache.jsonl")

    prompts = DEFAULT_LOCALIZATION_PROMPTS
    rng = random.Random(seed)

    base_dataset = get_dataset_by_name(dataset)
    selected_categories = parse_categories(categories)
    if selected_categories is not None:
        base_dataset.filter_categories(selected_categories)

    bbox_dataset = BBoxDataset(base_dataset)
    model, processor, device = load_model_and_processor(
        model_path, bf16, anomaly=anomaly
    )

    metrics = MetricsCalculator(iou_threshold)

    global_seen = 0
    for category in base_dataset.get_categories():
        meta = bbox_dataset.get_bbox_meta(category)

        for idx in tqdm(range(len(meta)), desc=f"Localization/{category}"):
            if limit > 0 and global_seen >= limit:
                break

            sample = meta[idx]
            gt = bool(sample.label)
            gt_boxes = [list(map(float, box)) for box in sample.bboxes]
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

            pred_boxes_ = parse_json_bboxes(resp)
            if pred_boxes_ is None:
                pred_boxes = []
            else:
                pred_boxes = pred_boxes_

            metrics.update(
                sample_index=global_seen,
                image_path=sample.image_path,
                label=gt,
                pred_boxes=pred_boxes,
                gt_boxes=gt_boxes,
            )
            global_seen += 1

        if limit > 0 and global_seen >= limit:
            break

    metrics.save(result_dir, dataset, seed)

    if visualize:
        visualize_bbox(metrics.get_samples(), result_dir, batch_size=16)


if __name__ == "__main__":
    app()

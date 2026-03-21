from dataclasses import dataclass
import copy
import random
from typing import Any

import torch
import typer
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from datasets import Dataset
from trl.trainer.grpo_trainer import GRPOTrainer
from trl.trainer.grpo_config import GRPOConfig

from common.localization import (
    match_boxes_at_threshold,
    parse_json_bboxes,
    DEFAULT_LOCALIZATION_PROMPTS,
)
from data.bbox_dataset import BBoxDataset
from data.cached_impl import (
    BTech,
    MPDD,
    MVTecAD,
    MVTecLOCO,
    RealIAD,
    RealIADDevidedByAngle,
    VisA,
    _3CAD,
)
from data.detection_dataset import DetectionDataset


# 你这个报错已经定位并修复，根因是多模态样本在进入 HF datasets 后被“字段对齐”，
# 文本块里也出现了 image=None，Qwen3-VL 的 chat template 用的是 image in content 判断，
# 结果每条样本被渲染出多余的图像占位符，最终触发索引越界。
class LocalizationGRPOTrainer(GRPOTrainer):
    def _tokenize_prompts(self, prompts: list[Any]):
        cleaned_prompts = self._clean_prompt_none_fields(prompts)
        return super()._tokenize_prompts(cleaned_prompts)

    @staticmethod
    def _clean_prompt_none_fields(prompts: list[Any]) -> list[Any]:
        cleaned = copy.deepcopy(prompts)
        for conversation in cleaned:
            if not isinstance(conversation, list):
                continue
            for message in conversation:
                if not isinstance(message, dict):
                    continue
                content = message.get("content")
                if not isinstance(content, list):
                    continue
                normalized_content: list[dict[str, Any]] = []
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    normalized_part = {k: v for k, v in part.items() if v is not None}
                    normalized_content.append(normalized_part)
                message["content"] = normalized_content
        return cleaned


@dataclass
class TrainSample:
    prompt: list[dict[str, Any]]
    gt_boxes: list[list[float]]
    label: bool
    image_path: str
    category: str


def get_dataset_by_name(dataset_name: str) -> DetectionDataset:
    registry: dict[str, Any] = {
        "mvtecad": MVTecAD,
        "visa": VisA,
        "realiad": RealIAD,
        "realiad_angle": RealIADDevidedByAngle,
        "mvtec_loco": MVTecLOCO,
        "mpdd": MPDD,
        "btad": BTech,
        "3cad": _3CAD,
    }
    key = dataset_name.lower()
    if key not in registry:
        raise ValueError(
            f"unknown dataset={dataset_name}, choices={sorted(registry.keys())}"
        )
    return registry[key]()


def extract_completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion

    if isinstance(completion, list) and len(completion) > 0:
        last_item = completion[-1]
        if isinstance(last_item, dict):
            content = last_item.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                text_parts: list[str] = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text_parts.append(str(part.get("text", "")))
                return "".join(text_parts)

    return str(completion)


def build_localization_reward(iou_threshold: float):
    def reward_fn(
        completions: list[Any],
        gt_boxes: list[list[list[float]]],
        label: list[bool],
        **_: Any,
    ) -> list[float]:
        rewards: list[float] = []
        for completion, sample_gt_boxes, sample_label in zip(
            completions, gt_boxes, label
        ):
            text = extract_completion_text(completion)
            pred_boxes = parse_json_bboxes(text)

            if pred_boxes is None:
                rewards.append(-1.0)
                continue

            tp, fp, fn, best_iou = match_boxes_at_threshold(
                pred_boxes,
                sample_gt_boxes,
                iou_threshold,
            )

            if sample_label and len(sample_gt_boxes) > 0:
                denom = 2 * tp + fp + fn
				# F1 = 2 * precision * recall / (precision + recall) = 2 * tp / (2 * tp + fp + fn) 
                box_f1 = (2 * tp / denom) if denom > 0 else 0.0
                reward = 0.6 * best_iou + 0.4 * box_f1
                rewards.append(reward)
            else:
                if len(pred_boxes) == 0:
                    rewards.append(1.0)
                else:
                    rewards.append(max(-1.0, 0.2 - 0.2 * len(pred_boxes)))

        return rewards

    return reward_fn


def parse_categories(categories: str) -> list[str] | None:
    parsed = [x.strip() for x in categories.split(",") if x.strip()]
    if len(parsed) == 0:
        return None
    return parsed


def build_grpo_dataset(
    dataset: str,
    categories: str,
    seed: int,
    limit: int,
) -> Any:
    rng = random.Random(seed)
    base_dataset = get_dataset_by_name(dataset)
    selected_categories = parse_categories(categories)
    bbox_dataset = BBoxDataset(base_dataset)

    rows: list[dict[str, Any]] = []
    seen = 0
    for category in base_dataset.get_categories():
        if selected_categories is not None and category not in selected_categories:
            continue

        meta = bbox_dataset.get_bbox_meta(category)
        for idx in range(len(meta)):
            if limit > 0 and seen >= limit:
                break

            sample = meta[idx]
            prompt_text = DEFAULT_LOCALIZATION_PROMPTS[
                rng.randrange(len(DEFAULT_LOCALIZATION_PROMPTS))
            ]
            prompt = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": sample.image_path},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]
            gt_boxes = [list(map(float, box)) for box in sample.bboxes]

            train_sample = TrainSample(
                prompt=prompt,
                gt_boxes=gt_boxes,
                label=bool(sample.label),
                image_path=sample.image_path,
                category=category,
            )
            rows.append(train_sample.__dict__)
            seen += 1

        if limit > 0 and seen >= limit:
            break

    return Dataset.from_list(rows)


app = typer.Typer(
    help="GRPO training for anomaly localization.", pretty_exceptions_enable=False
)


@app.command()
def main(
    model_path: str = "Qwen/Qwen3-VL-4B-Instruct",
    dataset: str = "mvtecad",
    categories: str = "",
    output_dir: str = "output/grpo_localization",
    seed: int = 42,
    limit: int = 0,
    iou_threshold: float = 0.5,
    learning_rate: float = 1e-6,
    num_train_epochs: float = 4.0,
    per_device_train_batch_size: int = 1,
    gradient_accumulation_steps: int = 8,
    num_generations: int = 4,
    max_completion_length: int = 128,
    logging_steps: int = 10,
    save_steps: int = 200,
    bf16: bool = True,
):

    train_dataset = build_grpo_dataset(dataset, categories, seed, limit)
    print(f"Built GRPO dataset with {len(train_dataset)} samples")

    dtype = torch.bfloat16 if bf16 else torch.float16
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=dtype,
        attn_implementation="flash_attention_2",
    )
    processor = AutoProcessor.from_pretrained(model_path)

    grpo_args = GRPOConfig(
        output_dir=output_dir,
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_generations=num_generations,
        max_completion_length=max_completion_length,
        logging_steps=logging_steps,
        save_steps=save_steps,
        bf16=bf16,
        remove_unused_columns=False,
    )

    trainer = LocalizationGRPOTrainer(
        model=model,
        args=grpo_args,
        processing_class=processor,
        reward_funcs=[build_localization_reward(iou_threshold)],
        train_dataset=train_dataset,
    )
    trainer.train(
        resume_from_checkpoint=True,
    )
    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)


if __name__ == "__main__":
    app()

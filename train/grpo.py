import copy
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
import typer
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.grpo_trainer import GRPOTrainer

from common.localization import match_boxes_at_threshold, parse_json_bboxes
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
    dataset: str
    category: str
    sample_key: str


def _normalize_image_value(image_path: Path, data_root: Path) -> str:
    try:
        return image_path.relative_to(data_root).as_posix()
    except ValueError:
        return image_path.as_posix()


def _sample_key(dataset_name: str, category: str, image_path: str, data_root: Path) -> str:
    image_value = _normalize_image_value(Path(image_path), data_root)
    return f"{dataset_name.lower()}::{category}::{image_value}"


def _load_grpo_keys(split_file: Path) -> set[str]:
    with split_file.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return set(payload["grpo_keys"])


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


def _f_beta(precision: float, recall: float, beta: float) -> float:
    beta2 = beta * beta
    denom = beta2 * precision + recall
    if denom <= 0.0:
        return 0.0
    return (1.0 + beta2) * precision * recall / denom


def build_localization_reward(
    iou_threshold: float,
    parse_fail_reward: float,
    positive_empty_penalty: float,
    negative_empty_reward: float,
    negative_box_penalty: float,
):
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
                rewards.append(parse_fail_reward)
                continue

            tp, fp, fn, best_iou = match_boxes_at_threshold(
                pred_boxes,
                sample_gt_boxes,
                iou_threshold,
            )

            if sample_label and len(sample_gt_boxes) > 0:
                if len(pred_boxes) == 0:
                    rewards.append(positive_empty_penalty)
                    continue

                precision = tp / max(tp + fp, 1)
                recall = tp / max(tp + fn, 1)
                f1 = (
                    2 * precision * recall / max(precision + recall, 1e-8)
                    if (precision + recall) > 0
                    else 0.0
                )
                f2 = _f_beta(precision, recall, beta=2.0)
                count_gap = abs(len(pred_boxes) - len(sample_gt_boxes))
                count_score = 1.0 - min(1.0, count_gap / max(len(sample_gt_boxes), 1))
                reward = 0.25 * best_iou + 0.45 * f2 + 0.20 * f1 + 0.10 * count_score
                rewards.append(float(reward))
            else:
                if len(pred_boxes) == 0:
                    rewards.append(negative_empty_reward)
                else:
                    rewards.append(max(-0.6, 0.1 - negative_box_penalty * len(pred_boxes)))

        return rewards

    return reward_fn


def _build_lora_model(
    base_model_path: str,
    bf16: bool,
    attn_implementation: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    tune_mm_mlp: bool,
):
    dtype = torch.bfloat16 if bf16 else torch.float16
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        base_model_path,
        torch_dtype=dtype,
        attn_implementation=attn_implementation,
    )

    for param in model.parameters():
        param.requires_grad = False

    modules_to_save = ["visual.merger"] if tune_mm_mlp else None
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
        modules_to_save=modules_to_save,
    )
    model = get_peft_model(model, lora_config)

    if tune_mm_mlp:
        for name, param in model.named_parameters():
            if "visual.merger" in name:
                param.requires_grad = True

    return model


def _load_model_for_grpo(
    base_model_path: str,
    sft_adapter_path: str,
    bf16: bool,
    attn_implementation: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    tune_mm_mlp: bool,
):
    if sft_adapter_path:
        dtype = torch.bfloat16 if bf16 else torch.float16
        base_model = Qwen3VLForConditionalGeneration.from_pretrained(
            base_model_path,
            torch_dtype=dtype,
            attn_implementation=attn_implementation,
        )
        model = PeftModel.from_pretrained(
            base_model,
            sft_adapter_path,
            is_trainable=True,
        )
        if tune_mm_mlp:
            for name, param in model.named_parameters():
                if "visual.merger" in name:
                    param.requires_grad = True
        return model

    return _build_lora_model(
        base_model_path=base_model_path,
        bf16=bf16,
        attn_implementation=attn_implementation,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        tune_mm_mlp=tune_mm_mlp,
    )


def _print_trainable_ratio(model) -> None:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    ratio = 100.0 * trainable / max(total, 1)
    print(f"trainable params: {trainable}/{total} ({ratio:.4f}%)")


def _build_grpo_rows(
    dataset_names: list[str],
    categories: str,
    data_root: Path,
    seed: int,
    grpo_keys: set[str],
    limit: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    selected_categories = parse_categories(categories)

    rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for dataset_name in dataset_names:
        base_dataset = get_dataset_by_name(dataset_name)
        if selected_categories is not None:
            base_dataset.filter_categories(selected_categories)
        bbox_dataset = BBoxDataset(base_dataset)

        for category in base_dataset.get_categories():
            meta = bbox_dataset.get_bbox_meta(category)
            for sample in meta:
                key = _sample_key(
                    dataset_name=dataset_name,
                    category=category,
                    image_path=sample.image_path,
                    data_root=data_root,
                )
                if key in seen_keys or key not in grpo_keys:
                    continue

                prompt_text = LOCALIZATION_PROMPTS[
                    rng.randrange(len(LOCALIZATION_PROMPTS))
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
                    dataset=dataset_name,
                    category=category,
                    sample_key=key,
                )
                rows.append(train_sample.__dict__)
                seen_keys.add(key)

    rng.shuffle(rows)
    if limit > 0:
        rows = rows[:limit]
    return rows


def build_grpo_dataset(
    datasets: str,
    categories: str,
    data_root: Path,
    seed: int,
    split_file: Path,
    limit: int,
) -> Dataset:
    dataset_names = [x.strip() for x in datasets.split(",") if x.strip()]
    grpo_keys = _load_grpo_keys(split_file)
    rows = _build_grpo_rows(
        dataset_names=dataset_names,
        categories=categories,
        data_root=data_root,
        seed=seed,
        grpo_keys=grpo_keys,
        limit=limit,
    )
    return Dataset.from_list(rows)


app = typer.Typer(
    help="GRPO training for anomaly localization after SFT warmup.",
    pretty_exceptions_enable=False,
)


@app.command()
def main(
    base_model_path: str = "Qwen/Qwen3-VL-4B-Instruct",
    sft_adapter_path: str = "output/sft_localization",
    datasets: str = "mvtecad",
    categories: str = "",
    data_root: str = "/root/zhaozy",
    split_file: str = "output/sft_grpo_split.json",
    output_dir: str = "output/grpo_localization",
    seed: int = 42,
    limit: int = 0,
    iou_threshold: float = 0.3,
    learning_rate: float = 4e-6,
    num_train_epochs: float = 5.0,
    per_device_train_batch_size: int = 8,
    gradient_accumulation_steps: int = 2,
    num_generations: int = 8,
    max_completion_length: int = 96,
    logging_steps: int = 10,
    save_steps: int = 200,
    bf16: bool = True,
    lora_r: int = 64,
    lora_alpha: int = 128,
    lora_dropout: float = 0.05,
    tune_mm_mlp: bool = True,
    parse_fail_reward: float = -1.0,
    positive_empty_penalty: float = -0.25,
    negative_empty_reward: float = 0.4,
    negative_box_penalty: float = 0.12,
    attn_implementation: str = "flash_attention_2",
    report_to: str = "none",
    resume_from_checkpoint: bool = False,
):
    train_dataset = build_grpo_dataset(
        datasets=datasets,
        categories=categories,
        data_root=Path(data_root),
        seed=seed,
        split_file=Path(split_file),
        limit=limit,
    )
    print(f"Built GRPO dataset with {len(train_dataset)} samples")

    model: Any = _load_model_for_grpo(
        base_model_path=base_model_path,
        sft_adapter_path=sft_adapter_path,
        bf16=bf16,
        attn_implementation=attn_implementation,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        tune_mm_mlp=tune_mm_mlp,
    )
    model.config.use_cache = False
    _print_trainable_ratio(model)

    processor = AutoProcessor.from_pretrained(base_model_path)

    report_to_value: list[str] = [] if report_to == "none" else [report_to]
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
        report_to=report_to_value,
    )

    trainer = LocalizationGRPOTrainer(
        model=cast(Any, model),
        args=grpo_args,
        processing_class=processor,
        reward_funcs=cast(
            Any,
            [
                build_localization_reward(
                    iou_threshold=iou_threshold,
                    parse_fail_reward=parse_fail_reward,
                    positive_empty_penalty=positive_empty_penalty,
                    negative_empty_reward=negative_empty_reward,
                    negative_box_penalty=negative_box_penalty,
                )
            ],
        ),
        train_dataset=train_dataset,
    )

    if resume_from_checkpoint:
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)

    meta = {
        "base_model_path": base_model_path,
        "sft_adapter_path": sft_adapter_path,
        "split_file": split_file,
        "datasets": datasets,
        "seed": seed,
        "iou_threshold": iou_threshold,
    }
    with (Path(output_dir) / "grpo_stage_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    app()

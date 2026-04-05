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

from common.localization import iou_xyxy, parse_json_bboxes
from data.bbox_dataset import BBoxDataset
from data.utils import get_dataset_by_name, parse_categories
from train.visualization import (
    BoxVisualizationInfo,
    save_box_group_visualization,
)

PROMPTS = [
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


class SingleBoxRewardSuite:
    def __init__(self):
        self._latest_records: list[BoxVisualizationInfo] = []

    def _compute_components(
        self,
        completions: list[Any],
        gt_box: list[list[float]],
        image_path: list[str],
    ) -> tuple[list[float], list[float], list[float], list[BoxVisualizationInfo]]:
        valid_rewards: list[float] = []
        iou_rewards: list[float] = []
        l1_rewards: list[float] = []
        records: list[BoxVisualizationInfo] = []

        for completion, sample_gt_box, sample_image_path in zip(
            completions, gt_box, image_path, strict=True
        ):
            text = extract_completion_text(completion)
            parsed = parse_json_bboxes(text)
            pred_boxs: list[list[float]] = []

            if parsed is None or len(parsed) == 0:
                valid_reward = -1
                iou_reward = 0.0
                l1_reward = 0.0
            else:
                pred_boxs = [[float(v) for v in box] for box in parsed]
                valid_reward = -0.3 * (
                    len(parsed) - 1
                )  # penalize more if more boxes are predicted
                ious = []
                l1s = []
                for pred_box in pred_boxs:
                    # l1: use the negative average absolute coordinate error, so summing
                    # valid+iou+l1 stays aligned with previous reward behavior.
                    l1 = (
                        sum(
                            abs(float(a) - float(b))
                            for a, b in zip(pred_box, sample_gt_box, strict=True)
                        )
                        / 4.0
                    )
                    iou = float(iou_xyxy(pred_box, sample_gt_box))
                    l1 = 1 - 3 * l1
                    ious.append(iou)
                    l1s.append(l1)
                iou_reward = max(ious)
                l1_reward = max(l1s)

            valid_rewards.append(float(valid_reward))
            iou_rewards.append(float(iou_reward))
            l1_rewards.append(float(l1_reward))
            records.append(
                BoxVisualizationInfo(
                    image_path=str(sample_image_path),
                    gt_box=[float(v) for v in sample_gt_box],
                    pred_boxs=pred_boxs,
                )
            )

        self._latest_records = records
        return valid_rewards, iou_rewards, l1_rewards, records

    def reward_valid(
        self,
        prompts: list[Any],
        completions: list[Any],
        gt_box: list[list[float]],
        image_path: list[str],
        **kwargs: Any,
    ) -> list[float]:
        valid_rewards, _iou_rewards, _l1_rewards, _records = self._compute_components(
            completions=completions,
            gt_box=gt_box,
            image_path=image_path,
        )
        return valid_rewards

    def reward_iou(
        self,
        prompts: list[Any],
        completions: list[Any],
        gt_box: list[list[float]],
        image_path: list[str],
        **kwargs: Any,
    ) -> list[float]:
        _valid_rewards, iou_rewards, _l1_rewards, _records = self._compute_components(
            completions=completions,
            gt_box=gt_box,
            image_path=image_path,
        )
        return iou_rewards

    def reward_l1(
        self,
        prompts: list[Any],
        completions: list[Any],
        gt_box: list[list[float]],
        image_path: list[str],
        **kwargs: Any,
    ) -> list[float]:
        _valid_rewards, _iou_rewards, l1_rewards, _records = self._compute_components(
            completions=completions,
            gt_box=gt_box,
            image_path=image_path,
        )
        return l1_rewards

    def pop_latest_groups(
        self, num_generations: int
    ) -> list[list[BoxVisualizationInfo]]:
        groups: list[list[BoxVisualizationInfo]] = []
        for start in range(0, len(self._latest_records), num_generations):
            groups.append(self._latest_records[start : start + num_generations])
        self._latest_records = []
        return groups


class SingleBoxGRPOTrainer(GRPOTrainer):
    def __init__(
        self,
        *args: Any,
        reward_suite: SingleBoxRewardSuite,
        visualization_every_steps: int,
        visualization_dir: str,
        **kwargs: Any,
    ):
        self._reward_suite = reward_suite
        self._visualization_every_steps = visualization_every_steps
        self._visualization_dir = Path(visualization_dir)
        self._visualization_dir.mkdir(parents=True, exist_ok=True)
        super().__init__(*args, **kwargs)

    def _tokenize_prompts(self, prompts: list[Any]):
        cleaned_prompts = self._clean_prompt_none_fields(prompts)
        return super()._tokenize_prompts(cleaned_prompts)

    @staticmethod
    def _clean_prompt_none_fields(prompts: list[Any]) -> list[Any]:
        cleaned = copy.deepcopy(prompts)
        for conversation in cleaned:
            for message in conversation:
                content = message.get("content")
                normalized_content = []
                for part in content:
                    normalized_content.append(
                        {k: v for k, v in part.items() if v is not None}
                    )
                message["content"] = normalized_content
        return cleaned

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        super().log(logs, start_time)
        if not self.accelerator.is_main_process:
            return
        if self.state.global_step % self._visualization_every_steps != 0:
            return

        groups = self._reward_suite.pop_latest_groups(int(self.num_generations or 1))
        if len(groups) == 0:
            return

        for group_idx, group_records in enumerate(groups):
            save_box_group_visualization(
                records=group_records,
                output_path=self._visualization_dir
                / f"step_{self.state.global_step:07d}_group_{group_idx:03d}.png",
            )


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


def load_model_for_grpo(
    base_model_path: str,
    sft_adapter_path: str,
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
    if sft_adapter_path:
        model = PeftModel.from_pretrained(model, sft_adapter_path, is_trainable=True)
        if tune_mm_mlp:
            active_adapter = model.active_adapter
            modules_to_save = (
                getattr(model.peft_config[active_adapter], "modules_to_save", None) or []
            )
            if "visual.merger" not in modules_to_save:
                raise ValueError(
                    "tune_mm_mlp=True 需要 SFT adapter 的 peft_config.modules_to_save 包含 visual.merger，"
                    "否则训练到的 visual.merger 参数不会被保存。"
                )
        else:
            for name, param in model.named_parameters():
                if "visual.merger" in name:
                    param.requires_grad = False
    else:
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
            task_type="CAUSAL_LM",
            modules_to_save=["visual.merger"] if tune_mm_mlp else None,
        )
        model = get_peft_model(model, lora_config)

    return model


def print_trainable_ratio(model) -> None:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    ratio = 100.0 * trainable / max(total, 1)
    print(f"trainable params: {trainable}/{total} ({ratio:.4f}%)")


@dataclass
class TrainSample:
    prompt: list[dict[str, Any]]
    gt_box: list[float]
    image_path: str
    dataset: str
    category: str


def build_grpo_dataset(
    datasets: str,
    categories: str,
    seed: int,
    limit: int,
) -> Dataset:
    rng = random.Random(seed)
    selected_categories = parse_categories(categories)

    rows: list[dict[str, Any]] = []
    dataset_names = [x.strip() for x in datasets.split(",") if x.strip()]
    for dataset_name in dataset_names:
        base_dataset = get_dataset_by_name(dataset_name)
        if selected_categories is not None:
            base_dataset.filter_categories(selected_categories)

        bbox_dataset = BBoxDataset(base_dataset)
        one_box_dataset = bbox_dataset.get_subset_by_bbox(bbox_count_range=(1, 1))

        for category in one_box_dataset.get_categories():
            meta = one_box_dataset.get_meta(category)
            for sample in meta:
                bboxes = cast(Any, sample).bboxes
                rows.append(
                    TrainSample(
                        prompt=[
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image", "image": sample.image_path},
                                    {"type": "text", "text": PROMPTS[0]},
                                ],
                            }
                        ],
                        gt_box=[float(v) for v in bboxes[0]],
                        image_path=sample.image_path,
                        dataset=dataset_name,
                        category=category,
                    ).__dict__
                )

    rng.shuffle(rows)
    if limit > 0:
        rows = rows[:limit]
    return Dataset.from_list(rows)


app = typer.Typer(
    help="Simplified GRPO training for single-box localization.",
    pretty_exceptions_enable=False,
)


@app.command()
def main(
    base_model_path: str = "Qwen/Qwen3-VL-4B-Instruct",
    sft_adapter_path: str = "output/sft_localization",
    datasets: str = "mvtecad,visa,realiad",
    categories: str = "",
    output_dir: str = "output/grpo_single_box2",
    seed: int = 42,
    limit: int = 0,
    learning_rate: float = 4e-6,
    num_train_epochs: float = 3.0,
    per_device_train_batch_size: int = 4,
    gradient_accumulation_steps: int = 4,
    num_generations: int = 4,
    max_completion_length: int = 96,
    logging_steps: int = 10,
    save_steps: int = 200,
    bf16: bool = True,
    lora_r: int = 64,
    lora_alpha: int = 128,
    lora_dropout: float = 0.05,
    tune_mm_mlp: bool = True,
    visualization_every_steps: int = 1,
    attn_implementation: str = "flash_attention_2",
    report_to: str = "none",
    resume_from_checkpoint: bool = False,
):
    train_dataset = build_grpo_dataset(
        datasets=datasets,
        categories=categories,
        seed=seed,
        limit=limit,
    )
    print(f"Built GRPO dataset with {len(train_dataset)} samples")

    model: Any = load_model_for_grpo(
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
    print_trainable_ratio(model)

    processor = AutoProcessor.from_pretrained(base_model_path)

    reward_suite = SingleBoxRewardSuite()

    report_to_value: list[str] = [] if report_to == "none" else [report_to]
    grpo_config_kwargs: dict[str, Any] = {
        "output_dir": output_dir,
        "learning_rate": learning_rate,
        "num_train_epochs": num_train_epochs,
        "per_device_train_batch_size": per_device_train_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "num_generations": num_generations,
        "max_completion_length": max_completion_length,
        "logging_steps": logging_steps,
        "save_steps": save_steps,
        "bf16": bf16,
        "remove_unused_columns": False,
        "report_to": report_to_value,
    }
    grpo_args = GRPOConfig(**grpo_config_kwargs)

    trainer = SingleBoxGRPOTrainer(
        model=cast(Any, model),
        args=grpo_args,
        processing_class=processor,
        reward_funcs=cast(
            Any,
            [
                reward_suite.reward_valid,
                reward_suite.reward_iou,
                reward_suite.reward_l1,
            ],
        ),
        train_dataset=train_dataset,
        reward_suite=reward_suite,
        visualization_every_steps=visualization_every_steps,
        visualization_dir=str(Path(output_dir) / "group_visualization"),
    )

    if resume_from_checkpoint:
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)

    with (Path(output_dir) / "grpo_meta.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "base_model_path": base_model_path,
                "sft_adapter_path": sft_adapter_path,
                "datasets": datasets,
                "seed": seed,
                "single_box_only": True,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


if __name__ == "__main__":
    app()

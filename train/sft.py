import json
import random
from pathlib import Path
from types import SimpleNamespace

import torch
import typer
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
)

from qwen_vl_finetune.qwenvl import data as qwenvl_data_registry
from qwen_vl_finetune.qwenvl.data.data_processor import make_supervised_data_module


def _parse_paths(value: str) -> list[Path]:
    return [Path(x.strip()) for x in value.split(",") if x.strip()]


def _ensure_sample_key(item: dict) -> str:
    key = str(item.get("sample_key", "")).strip()
    if key:
        return key
    dataset = str(item["dataset"]).lower()
    category = str(item["category"])
    image = str(item["image"])
    return f"{dataset}::{category}::{image}"


def _load_and_deduplicate_items(annotation_paths: list[Path]) -> list[dict]:
    key_to_item: dict[str, dict] = {}
    for path in annotation_paths:
        with path.open("r", encoding="utf-8") as f:
            items = json.load(f)
        for item in items:
            key = _ensure_sample_key(item)
            normalized = dict(item)
            normalized["sample_key"] = key
            key_to_item[key] = normalized
    return list(key_to_item.values())


def _split_keys(
    keys: list[str], sft_ratio: float, seed: int
) -> tuple[set[str], set[str]]:
    ordered = list(keys)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    split = int(len(ordered) * sft_ratio)
    sft_keys = set(ordered[:split])
    grpo_keys = set(ordered[split:])
    return sft_keys, grpo_keys


def _save_split_file(
    split_file: Path,
    seed: int,
    sft_ratio: float,
    annotation_paths: list[Path],
    sft_keys: set[str],
    grpo_keys: set[str],
) -> None:
    split_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": seed,
        "sft_ratio": sft_ratio,
        "annotation_paths": [str(x) for x in annotation_paths],
        "sft_keys": sorted(sft_keys),
        "grpo_keys": sorted(grpo_keys),
    }
    with split_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _build_model_with_lora(
    model_path: str,
    bf16: bool,
    attn_implementation: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    tune_mm_mlp: bool,
):
    dtype = torch.bfloat16 if bf16 else torch.float16
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=dtype,
        attn_implementation=attn_implementation,
    )
    model.config.use_cache = False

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


def _print_trainable_ratio(model) -> None:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    ratio = 100.0 * trainable / max(total, 1)
    print(f"trainable params: {trainable}/{total} ({ratio:.4f}%)")


app = typer.Typer(pretty_exceptions_enable=False)


@app.command()
def main(
    model_path: str = "Qwen/Qwen3-VL-4B-Instruct",
    annotation_paths: str = "/root/zhaozy/AnomalyOV_data/jsons/localization_mvtecad.json,/root/zhaozy/AnomalyOV_data/jsons/localization_visa.json,/root/zhaozy/AnomalyOV_data/jsons/localization_realiad.json",
    data_root: str = "/root/zhaozy",
    output_dir: str = "output/sft_localization",
    split_file: str = "output/sft_grpo_split.json",
    sft_ratio: float = 0.3,
    seed: int = 42,
    max_sft_samples: int = 0,
    learning_rate: float = 1e-5,
    num_train_epochs: float = 1.0,
    per_device_train_batch_size: int = 8,
    gradient_accumulation_steps: int = 2,
    warmup_ratio: float = 0.03,
    logging_steps: int = 10,
    save_steps: int = 200,
    dataloader_num_workers: int = 4,
    model_max_length: int = 4096,
    max_pixels: int = 50176,
    min_pixels: int = 784,
    bf16: bool = True,
    lora_r: int = 64,
    lora_alpha: int = 128,
    lora_dropout: float = 0.05,
    tune_mm_mlp: bool = True,
    attn_implementation: str = "flash_attention_2",
    report_to: str = "none",
    deepspeed: str = "",
    resume_from_checkpoint: bool = False,
):
    ann_paths = _parse_paths(annotation_paths)
    items = _load_and_deduplicate_items(ann_paths)
    keys = [str(item["sample_key"]) for item in items]
    sft_keys, grpo_keys = _split_keys(keys, sft_ratio, seed)

    sft_items = [item for item in items if item["sample_key"] in sft_keys]
    if max_sft_samples > 0 and len(sft_items) > max_sft_samples:
        rng = random.Random(seed)
        sft_items = rng.sample(sft_items, max_sft_samples)

    output_path = Path(output_dir)
    runtime_dir = output_path / "runtime_data"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    sft_data_path = runtime_dir / "sft_train.json"

    with sft_data_path.open("w", encoding="utf-8") as f:
        json.dump(sft_items, f, ensure_ascii=False, indent=2)

    _save_split_file(
        Path(split_file),
        seed=seed,
        sft_ratio=sft_ratio,
        annotation_paths=ann_paths,
        sft_keys=sft_keys,
        grpo_keys=grpo_keys,
    )

    dataset_key = "runtime_localization_sft"
    qwenvl_data_registry.data_dict[dataset_key] = {
        "annotation_path": str(sft_data_path),
        "data_path": data_root,
        "sample_type": "complex",
    }

    model = _build_model_with_lora(
        model_path=model_path,
        bf16=bf16,
        attn_implementation=attn_implementation,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        tune_mm_mlp=tune_mm_mlp,
    )
    _print_trainable_ratio(model)

    processor = AutoProcessor.from_pretrained(model_path)
    processor.tokenizer.model_max_length = model_max_length

    data_args = SimpleNamespace(
        dataset_use=dataset_key,
        simple_dataset_use="",
        data_flatten=False,
        data_packing=False,
        model_type="qwen3vl",
        max_pixels=max_pixels,
        min_pixels=min_pixels,
        video_max_frames=8,
        video_min_frames=4,
        video_max_pixels=1024 * 28 * 28,
        video_min_pixels=256 * 28 * 28,
        video_fps=2,
        enable_vision_dropout=False,
        complex_dropout=0.0,
        simple_dropout=0.5,
    )

    data_module = make_supervised_data_module(processor, data_args=data_args)

    report_to_value: list[str] = [] if report_to == "none" else [report_to]
    train_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        lr_scheduler_type="cosine",
        weight_decay=0.0,
        max_grad_norm=1.0,
        logging_steps=logging_steps,
        save_steps=save_steps,
        save_total_limit=2,
        bf16=bf16,
        fp16=(not bf16),
        gradient_checkpointing=True,
        dataloader_num_workers=dataloader_num_workers,
        remove_unused_columns=False,
        eval_strategy="no",
        report_to=report_to_value,
        deepspeed=deepspeed if deepspeed else None,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        processing_class=processor.tokenizer,
        **data_module,
    )

    if resume_from_checkpoint:
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    trainer.save_state()
    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)

    meta = {
        "base_model_path": model_path,
        "split_file": split_file,
        "sft_ratio": sft_ratio,
        "seed": seed,
        "annotation_paths": [str(x) for x in ann_paths],
    }
    with (output_path / "sft_stage_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"SFT samples: {len(sft_items)}")
    print(f"Saved split file to: {split_file}")


if __name__ == "__main__":
    app()

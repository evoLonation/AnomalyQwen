from __future__ import annotations

import gc
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from PIL import Image as PILImage
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from common.localization import parse_json_bboxes
from qwen3_vl_custom.configuration_qwen3_vl import Qwen3VLConfig as CustomQwen3VLConfig
from qwen3_vl_custom.modeling_qwen3_vl import (
    Qwen3VLForConditionalGeneration as CustomQwen3VLForConditionalGeneration,
)
from qwen3_vl_custom.processing_qwen3_vl import (
    Qwen3VLProcessor as CustomQwen3VLProcessor,
)


@dataclass(slots=True)
class ModelSpec:
    display_name: str
    model_path: str
    base_model_path: str | None = None
    is_custom_anomaly: bool = False
    enable_anomaly_expert: bool = False
    task_type: str = "reasoning"


@dataclass(slots=True)
class LoadedModel:
    spec: ModelSpec
    model: Any
    processor: Any
    device: torch.device
    resolved_model_path: str
    resolved_base_model_path: str | None
    is_adapter: bool


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _resolve_existing_path(path_str: str | None) -> Path | None:
    if not path_str:
        return None

    raw = Path(path_str).expanduser()
    candidates = [raw]
    if not raw.is_absolute():
        candidates.append((_repo_root() / raw).resolve())

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _looks_like_full_model_dir(path: Path) -> bool:
    return path.is_dir() and (path / "config.json").exists() and any(
        (path / marker).exists()
        for marker in [
            "model.safetensors.index.json",
            "model.safetensors",
            "pytorch_model.bin",
            "pytorch_model.bin.index.json",
        ]
    )


def _looks_like_adapter_dir(path: Path) -> bool:
    return path.is_dir() and (path / "adapter_config.json").exists()


def _checkpoint_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"checkpoint-(\d+)$", path.name)
    if match is None:
        return (-1, path.name)
    return (int(match.group(1)), path.name)


def resolve_model_artifact(path_str: str) -> str:
    path = _resolve_existing_path(path_str)
    if path is None:
        return path_str

    if _looks_like_full_model_dir(path) or _looks_like_adapter_dir(path):
        return path.as_posix()

    checkpoints = sorted(
        [
            candidate
            for candidate in path.glob("checkpoint-*")
            if _looks_like_adapter_dir(candidate) or _looks_like_full_model_dir(candidate)
        ],
        key=_checkpoint_sort_key,
    )
    if checkpoints:
        return checkpoints[-1].as_posix()
    return path.as_posix()


def _read_adapter_base_model_path(adapter_dir: Path) -> str | None:
    config_path = adapter_dir / "adapter_config.json"
    if not config_path.exists():
        return None
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    return payload.get("base_model_name_or_path")


def resolve_base_model_path(
    model_path: str,
    explicit_base_model_path: str | None,
) -> str | None:
    if explicit_base_model_path:
        resolved = _resolve_existing_path(explicit_base_model_path)
        return resolved.as_posix() if resolved is not None else explicit_base_model_path

    model_artifact = _resolve_existing_path(resolve_model_artifact(model_path))
    if model_artifact is None or not _looks_like_adapter_dir(model_artifact):
        return None

    configured = _read_adapter_base_model_path(model_artifact)
    if configured is None:
        return None

    resolved = _resolve_existing_path(configured)
    if resolved is not None:
        return resolved.as_posix()
    return configured


def load_model_bundle(
    spec: ModelSpec,
    *,
    bf16: bool = True,
    attn_implementation: str = "flash_attention_2",
) -> LoadedModel:
    dtype = torch.bfloat16 if bf16 else torch.float16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    resolved_model_path = resolve_model_artifact(spec.model_path)
    model_path_obj = _resolve_existing_path(resolved_model_path)
    resolved_base_model_path = resolve_base_model_path(
        resolved_model_path,
        spec.base_model_path,
    )
    is_adapter = model_path_obj is not None and _looks_like_adapter_dir(model_path_obj)

    if model_path_obj is not None and _looks_like_full_model_dir(model_path_obj):
        if spec.is_custom_anomaly:
            config = CustomQwen3VLConfig.from_pretrained(resolved_model_path)
            model = CustomQwen3VLForConditionalGeneration.from_pretrained(
                resolved_model_path,
                config=config,
                torch_dtype=dtype,
                attn_implementation=attn_implementation,
            )
            processor = CustomQwen3VLProcessor.from_pretrained(
                resolved_model_path,
                num_anomaly_tokens=int(config.anomaly_num_tokens),
            )
        else:
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                resolved_model_path,
                torch_dtype=dtype,
                attn_implementation=attn_implementation,
            )
            processor = AutoProcessor.from_pretrained(resolved_model_path)
    elif is_adapter:
        if resolved_base_model_path is None:
            raise ValueError(f"adapter {resolved_model_path} has no resolvable base model path")
        if spec.is_custom_anomaly:
            config = CustomQwen3VLConfig.from_pretrained(resolved_base_model_path)
            base_model = CustomQwen3VLForConditionalGeneration.from_pretrained(
                resolved_base_model_path,
                config=config,
                torch_dtype=dtype,
                attn_implementation=attn_implementation,
            )
            model = PeftModel.from_pretrained(base_model, resolved_model_path)
            processor = CustomQwen3VLProcessor.from_pretrained(
                resolved_model_path,
                num_anomaly_tokens=int(config.anomaly_num_tokens),
            )
        else:
            base_model = Qwen3VLForConditionalGeneration.from_pretrained(
                resolved_base_model_path,
                torch_dtype=dtype,
                attn_implementation=attn_implementation,
            )
            model = PeftModel.from_pretrained(base_model, resolved_model_path)
            processor = AutoProcessor.from_pretrained(resolved_model_path)
    else:
        if spec.is_custom_anomaly:
            config = CustomQwen3VLConfig.from_pretrained(resolved_model_path)
            model = CustomQwen3VLForConditionalGeneration.from_pretrained(
                resolved_model_path,
                config=config,
                torch_dtype=dtype,
                attn_implementation=attn_implementation,
            )
            processor = CustomQwen3VLProcessor.from_pretrained(
                resolved_model_path,
                num_anomaly_tokens=int(config.anomaly_num_tokens),
            )
        else:
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                resolved_model_path,
                torch_dtype=dtype,
                attn_implementation=attn_implementation,
            )
            processor = AutoProcessor.from_pretrained(resolved_model_path)

    model.to(device)
    model.eval()

    return LoadedModel(
        spec=spec,
        model=model,
        processor=processor,
        device=device,
        resolved_model_path=resolved_model_path,
        resolved_base_model_path=resolved_base_model_path,
        is_adapter=is_adapter,
    )


def unload_model_bundle(bundle: LoadedModel | None) -> None:
    if bundle is None:
        return
    del bundle.model
    del bundle.processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate_single_turn(
    bundle: LoadedModel,
    image_path: str | Path,
    user_text: str,
    *,
    max_new_tokens: int = 256,
) -> str:
    image_path = Path(image_path)
    image = PILImage.open(image_path).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": user_text},
            ],
        }
    ]
    text = bundle.processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = bundle.processor(
        text=[text],
        images=[image],
        return_tensors="pt",
        **(
            {"enable_anomaly_expert": True}
            if bundle.spec.enable_anomaly_expert
            else {}
        ),
    )
    inputs = {
        key: value.to(bundle.device) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }

    with torch.no_grad():
        out = bundle.model.generate(
            **inputs,
            do_sample=False,
            temperature=0.0,
            max_new_tokens=max_new_tokens,
        )
    input_len = inputs["input_ids"].shape[1]
    new_tokens = out[:, input_len:]
    return bundle.processor.tokenizer.batch_decode(
        new_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()


def generate_multi_turn(
    bundle: LoadedModel,
    image_path: str | Path,
    questions: list[str],
    *,
    max_new_tokens: int = 256,
) -> list[str]:
    image_path = Path(image_path)
    image = PILImage.open(image_path).convert("RGB")
    messages: list[dict[str, Any]] = []
    answers: list[str] = []

    for turn_i, question in enumerate(questions):
        if turn_i == 0:
            user_content = [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": question},
            ]
        else:
            user_content = [{"type": "text", "text": question}]
        messages.append({"role": "user", "content": user_content})

        text = bundle.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = bundle.processor(
            text=[text],
            images=[image],
            return_tensors="pt",
            **(
                {"enable_anomaly_expert": True}
                if bundle.spec.enable_anomaly_expert
                else {}
            ),
        )
        inputs = {
            key: value.to(bundle.device) if torch.is_tensor(value) else value
            for key, value in inputs.items()
        }

        with torch.no_grad():
            out = bundle.model.generate(
                **inputs,
                do_sample=False,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
            )
        input_len = inputs["input_ids"].shape[1]
        new_tokens = out[:, input_len:]
        answer = bundle.processor.tokenizer.batch_decode(
            new_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()
        answers.append(answer)
        messages.append(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": answer}],
            }
        )
    return answers


def parse_localization_output(text: str) -> list[list[float]]:
    parsed = parse_json_bboxes(text)
    if parsed is None:
        return []
    return parsed

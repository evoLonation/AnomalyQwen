import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, cast

import torch
from PIL import Image

from qwen3_vl_custom.modeling_qwen3_vl import Qwen3VLForConditionalGeneration
from qwen3_vl_custom.processing_qwen3_vl import Qwen3VLProcessor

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


class JsonlAppendCache:
    def __init__(self, cache_path: Path):
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.entries: list[dict[str, Any]] = []
        self.cursor = 0

        if self.cache_path.exists():
            with open(self.cache_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    self.entries.append(json.loads(line))

    def get_or_run_record(
        self,
        *,
        infer_fn: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        if self.cursor < len(self.entries):
            entry = self.entries[self.cursor]
            self.cursor += 1
            return entry

        record = infer_fn()

        with open(self.cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.entries.append(record)
        self.cursor += 1
        return record


def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s


def yes_no_from_text(text: str) -> bool | None:
    s = normalize_text(text)
    yes_hits = ["yes", "there is", "an anomaly", "defect", "abnormal"]
    no_hits = ["no", "no anomaly", "normal", "no defect"]

    yes = any(k in s for k in yes_hits)
    no = any(k in s for k in no_hits)

    if yes and not no:
        return True
    if no and not yes:
        return False
    if "yes" in s:
        return True
    if "no" in s:
        return False
    return None


def load_model_and_processor(model_path: str, bf16: bool):
    dtype = torch.bfloat16 if bf16 else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading model from: {model_path}")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_path), torch_dtype=dtype, attn_implementation="flash_attention_2"
    )
    processor = Qwen3VLProcessor.from_pretrained(str(model_path))
    model.to(cast(Any, device))
    model.eval()
    return model, processor, device


def generate_one(
    model,
    processor,
    image_path: Path,
    user_text: str,
    max_new_tokens: int,
    device: str,
) -> str:
    image = Image.open(image_path).convert("RGB")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": user_text},
            ],
        }
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}

    with torch.no_grad():
        out = model.generate(
            **inputs,
            do_sample=False,
            temperature=0.0,
            max_new_tokens=max_new_tokens,
        )

    input_len = inputs["input_ids"].shape[1]
    new_tokens = out[:, input_len:]
    return processor.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[
        0
    ].strip()


def generate_multi_turn(
    model,
    processor,
    image_path: Path,
    questions: list[str],
    max_new_tokens: int,
    device: str,
) -> list[dict[str, str]]:
    image = Image.open(image_path).convert("RGB")
    messages: list[dict[str, Any]] = []
    conversation: list[dict[str, str]] = []

    for turn_i, question in enumerate(questions):
        if turn_i == 0:
            user_content: list[dict[str, Any]] = [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": question},
            ]
        else:
            user_content = [{"type": "text", "text": question}]

        user_msg = {"role": "user", "content": user_content}
        messages.append(user_msg)

        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=[text], images=[image], return_tensors="pt")
        inputs = {
            k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()
        }

        with torch.no_grad():
            out = model.generate(
                **inputs,
                do_sample=False,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
            )

        input_len = inputs["input_ids"].shape[1]
        new_tokens = out[:, input_len:]
        answer = processor.tokenizer.batch_decode(
            new_tokens, skip_special_tokens=True
        )[0].strip()

        assistant_msg = {
            "role": "assistant",
            "content": [{"type": "text", "text": answer}],
        }
        messages.append(assistant_msg)
        conversation.append({"input": question, "output": answer})

    return conversation


def ensure_result_dir(name: str) -> Path:
    result_dir = Path("result") / name
    result_dir.mkdir(parents=True, exist_ok=True)
    return result_dir


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_prompts(prompt_file: Path | None, default_prompts: list[str]) -> list[str]:
    if prompt_file is None:
        return default_prompts

    with open(prompt_file, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if not isinstance(payload, list) or not payload:
        raise ValueError("prompt file must be a non-empty JSON array of strings")

    prompts = [str(x).strip() for x in payload if str(x).strip()]
    if not prompts:
        raise ValueError("prompt file has no valid prompt")
    return prompts


def get_dataset_by_name(dataset_name: str) -> DetectionDataset:
    registry: dict[str, Callable[[], DetectionDataset]] = {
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


def parse_categories(categories: str) -> list[str] | None:
    cats = [x.strip() for x in categories.split(",") if x.strip()]
    if not cats:
        return None
    return cats

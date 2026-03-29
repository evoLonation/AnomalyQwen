import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, cast

import torch
from PIL import Image

from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor
from qwen3_vl_custom.modeling_qwen3_vl import Qwen3VLForConditionalGeneration as CustomQwen3VLForConditionalGeneration
from qwen3_vl_custom.processing_qwen3_vl import Qwen3VLProcessor as CustomQwen3VLProcessor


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


def load_model_and_processor(model_path: str, bf16: bool, anomaly: bool = False):
    dtype = torch.bfloat16 if bf16 else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading model from: {model_path}")
    if anomaly:
        model = CustomQwen3VLForConditionalGeneration.from_pretrained(
            str(model_path), torch_dtype=dtype, attn_implementation="flash_attention_2"
        )
        processor = CustomQwen3VLProcessor.from_pretrained(
            str(model_path),
            num_anomaly_tokens=int(model.config.anomaly_num_tokens),
        )
    else:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(model_path), torch_dtype=dtype, attn_implementation="flash_attention_2"
        )
        processor = Qwen3VLProcessor.from_pretrained(str(model_path))
    model.to(cast(Any, device))
    model.eval()
    return model, processor, device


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

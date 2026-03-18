#!/usr/bin/env python3
import argparse
import importlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Optional

import torch
from PIL import Image
from tqdm import tqdm
from transformers import (
    AutoProcessor,
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration,
)


def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s


def token_f1(pred: str, ref: str) -> float:
    p = normalize_text(pred).split()
    r = normalize_text(ref).split()
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0
    p_count = {}
    for t in p:
        p_count[t] = p_count.get(t, 0) + 1
    r_count = {}
    for t in r:
        r_count[t] = r_count.get(t, 0) + 1
    overlap = 0
    for t, c in p_count.items():
        overlap += min(c, r_count.get(t, 0))
    if overlap == 0:
        return 0.0
    precision = overlap / len(p)
    recall = overlap / len(r)
    return 2 * precision * recall / (precision + recall)


def yes_no_from_text(text: str) -> Optional[bool]:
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

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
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
    return processor.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


@dataclass
class EvalStats:
    n_samples: int = 0
    n_detection_parsed: int = 0
    n_detection_positive_pred: int = 0
    n_detection_positive_gt: int = 0
    n_detection_true_positive: int = 0
    reasoning_f1_sum: float = 0.0
    reasoning_turns: int = 0


def compute_bertscore_f1(
    preds: List[str],
    refs: List[str],
    device: str,
    model_type: Optional[str],
    batch_size: int,
) -> List[float]:
    bert_score_mod = importlib.import_module("bert_score")
    bert_score_fn = bert_score_mod.score

    kwargs = {
        "lang": "en",
        "batch_size": batch_size,
        "verbose": False,
        "device": "cuda" if device == "cuda" else "cpu",
    }
    if model_type:
        kwargs["model_type"] = model_type

    _, _, f1 = bert_score_fn(preds, refs, **kwargs)
    return [float(x) for x in f1]


def apply_image_resolution_policy(processor, min_pixels: int, max_pixels: int) -> None:
    ip = processor.image_processor
    if hasattr(ip, "min_pixels"):
        ip.min_pixels = min_pixels
    if hasattr(ip, "max_pixels"):
        ip.max_pixels = max_pixels

    # Some processor variants also read from size dict.
    if hasattr(ip, "size") and isinstance(ip.size, dict):
        if "shortest_edge" in ip.size:
            ip.size["shortest_edge"] = min_pixels
        if "longest_edge" in ip.size:
            ip.size["longest_edge"] = max_pixels


def main():
    parser = argparse.ArgumentParser(description="Evaluate finetuned Qwen-VL on visa_dr.json")
    parser.add_argument("--model_path", required=True, help="Finetuned checkpoint path")
    parser.add_argument("--bench_json", required=True, help="Path to visa_dr.json")
    parser.add_argument(
        "--image_root",
        required=True,
        help="Image root directory, e.g. /root/zhaozy/AnomalyOV_data/images",
    )
    parser.add_argument(
        "--mode",
        choices=["detection", "reasoning", "both"],
        default="both",
        help="What to evaluate",
    )
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--min_pixels", type=int, default=784, help="Min image pixels policy")
    parser.add_argument("--max_pixels", type=int, default=50176, help="Max image pixels policy")
    parser.add_argument("--limit", type=int, default=0, help="0 means all samples")
    parser.add_argument("--output", default="./output/visa_dr_eval_results.json")
    parser.add_argument("--bf16", action="store_true", help="Use bfloat16")
    parser.add_argument("--bertscore", action="store_true", help="Enable BERTScore for reasoning turns")
    parser.add_argument(
        "--bertscore_model_type",
        default="",
        help="Optional bert-score model_type, empty means package default",
    )
    parser.add_argument("--bertscore_batch_size", type=int, default=64)
    args = parser.parse_args()

    dtype = torch.bfloat16 if args.bf16 else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading model from: {args.model_path}")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=dtype, attn_implementation="flash_attention_2"
    )
    processor = AutoProcessor.from_pretrained(args.model_path)
    apply_image_resolution_policy(processor, args.min_pixels, args.max_pixels)
    print(
        f"Image resolution policy: min_pixels={args.min_pixels}, max_pixels={args.max_pixels}"
    )
    model.to(device)
    model.eval()

    with open(args.bench_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    if args.limit > 0:
        data = data[: args.limit]

    image_root = Path(args.image_root)
    stats = EvalStats()
    outputs: List[Dict[str, Any]] = []
    bertscore_preds: List[str] = []
    bertscore_refs: List[str] = []
    bertscore_locs: List[tuple[int, int]] = []

    for sample in tqdm(data, desc="Evaluating"):
        sample_idx = stats.n_samples
        rel_image = sample["image"]
        image_path = image_root / rel_image

        rec: Dict[str, Any] = {
            "index": sample.get("index"),
            "image": rel_image,
            "pred": {},
            "ref": {
                "questions": sample.get("questions", []),
                "answers": sample.get("answers", []),
            },
        }

        # visa_dr.json in your workspace is anomaly-only; infer GT from path for detection metrics.
        gt_is_anomaly = "/Anomaly/" in f"/{rel_image}/" or rel_image.startswith("Anomaly/")

        if args.mode in ("detection", "both"):
            q_det = "Are there any visible anomalies in the image? Please answer Yes or No first."
            det_resp = generate_one(
                model, processor, image_path, q_det, args.max_new_tokens, device
            )
            det_pred = yes_no_from_text(det_resp)
            rec["pred"]["detection_question"] = q_det
            rec["pred"]["detection_answer"] = det_resp
            rec["pred"]["detection_pred"] = det_pred
            rec["pred"]["detection_gt"] = gt_is_anomaly

            stats.n_detection_positive_gt += int(gt_is_anomaly)
            if det_pred is not None:
                stats.n_detection_parsed += 1
                stats.n_detection_positive_pred += int(det_pred)
                if det_pred and gt_is_anomaly:
                    stats.n_detection_true_positive += 1

        if args.mode in ("reasoning", "both"):
            qs = sample.get("questions", [])
            refs = sample.get("answers", [])
            pred_answers = []
            turn_scores = []
            if args.bertscore:
                rec["pred"]["reasoning_turn_bertscore_f1"] = [None] * len(qs)

            for i, q in enumerate(qs):
                resp = generate_one(
                    model, processor, image_path, q, args.max_new_tokens, device
                )
                pred_answers.append(resp)
                if i < len(refs):
                    score = token_f1(resp, refs[i])
                    turn_scores.append(score)
                    stats.reasoning_f1_sum += score
                    stats.reasoning_turns += 1
                    if args.bertscore:
                        bertscore_preds.append(resp)
                        bertscore_refs.append(refs[i])
                        bertscore_locs.append((sample_idx, i))

            rec["pred"]["reasoning_answers"] = pred_answers
            rec["pred"]["reasoning_turn_f1"] = turn_scores

        outputs.append(rec)
        stats.n_samples += 1

    summary: Dict[str, Any] = {
        "n_samples": stats.n_samples,
        "mode": args.mode,
        "min_pixels": args.min_pixels,
        "max_pixels": args.max_pixels,
    }

    if args.mode in ("detection", "both"):
        # For anomaly-only set, this is positive recall proxy.
        pos_recall = (
            stats.n_detection_true_positive / stats.n_detection_positive_gt
            if stats.n_detection_positive_gt > 0
            else None
        )
        summary.update(
            {
                "detection_parsed_rate": (
                    stats.n_detection_parsed / stats.n_samples if stats.n_samples else None
                ),
                "detection_positive_rate": (
                    stats.n_detection_positive_pred / stats.n_detection_parsed
                    if stats.n_detection_parsed
                    else None
                ),
                "detection_positive_recall": pos_recall,
                "note": "visa_dr.json appears anomaly-only in this workspace; negative-class metrics are unavailable.",
            }
        )

    if args.mode in ("reasoning", "both"):
        summary["reasoning_avg_token_f1"] = (
            stats.reasoning_f1_sum / stats.reasoning_turns if stats.reasoning_turns else None
        )
        if args.bertscore:
            if bertscore_preds:
                try:
                    bertscore_f1 = compute_bertscore_f1(
                        preds=bertscore_preds,
                        refs=bertscore_refs,
                        device=device,
                        model_type=args.bertscore_model_type or None,
                        batch_size=args.bertscore_batch_size,
                    )
                    for (s_idx, t_idx), v in zip(bertscore_locs, bertscore_f1):
                        outputs[s_idx]["pred"]["reasoning_turn_bertscore_f1"][t_idx] = v
                    summary["reasoning_avg_bertscore_f1"] = sum(bertscore_f1) / len(bertscore_f1)
                except ImportError:
                    summary["reasoning_avg_bertscore_f1"] = None
                    summary["bertscore_note"] = "bertscore not installed; run pip install bert-score"
                except Exception as e:
                    summary["reasoning_avg_bertscore_f1"] = None
                    summary["bertscore_note"] = f"bertscore failed: {e}"
            else:
                summary["reasoning_avg_bertscore_f1"] = None

    result = {"summary": summary, "samples": outputs}

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()

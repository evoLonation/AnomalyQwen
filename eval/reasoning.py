from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import bert_score
import typer
from tqdm import tqdm

from eval.common import (
    JsonlAppendCache,
    ensure_result_dir,
    load_model_and_processor,
)
from common.generate import generate_multi_turn


@dataclass
class ReasoningCounts:
    samples: int = 0
    turns: int = 0


class MetricsCalculator:
    def __init__(self):
        self._counts = ReasoningCounts()
        self._samples: list[dict[str, Any]] = []
        self._bertscore_preds: list[str] = []
        self._bertscore_refs: list[str] = []
        self._bertscore_locs: list[tuple[int, int]] = []

    def update(
        self,
        sample_index: int,
        rel_image: str,
        questions: list[Any],
        refs: list[Any],
        pred_answers: list[str],
    ):
        self._counts.samples += 1
        self._counts.turns += min(len(pred_answers), len(refs))

        matched_turns = min(len(pred_answers), len(refs))
        for i in range(matched_turns):
            self._bertscore_preds.append(pred_answers[i])
            self._bertscore_refs.append(str(refs[i]))
            self._bertscore_locs.append((sample_index, i))

        self._samples.append(
            {
                "index": sample_index,
                "image": rel_image,
                "turns": len(questions),
                "matched_turns": matched_turns,
                "bertscore_f1": [None] * matched_turns,
            }
        )

    def save(
        self,
        result_dir: Path,
        bertscore_model_type: str,
        bertscore_batch_size: int,
        device: str,
    ) -> None:
        summary: dict[str, Any] = {
            "task": "reasoning",
            "n_samples": self._counts.samples,
            "n_turns": self._counts.turns,
        }

        if self._bertscore_preds:
            kwargs: dict[str, Any] = {
                "lang": "en",
                "batch_size": bertscore_batch_size,
                "verbose": False,
                "device": "cuda" if device == "cuda" else "cpu",
            }
            if bertscore_model_type:
                kwargs["model_type"] = bertscore_model_type

            _, _, f1 = bert_score.score(
                self._bertscore_preds,
                self._bertscore_refs,
                **kwargs,
            )
            bertscore_f1 = [float(x) for x in f1]
            for (sample_i, turn_i), value in zip(self._bertscore_locs, bertscore_f1):
                self._samples[sample_i]["bertscore_f1"][turn_i] = value
            summary["reasoning_avg_bertscore_f1"] = sum(bertscore_f1) / len(
                bertscore_f1
            )

        with open(result_dir / "reasoning_results.json", "w", encoding="utf-8") as f:
            json.dump(
                {"summary": summary, "samples": self._samples},
                f,
                ensure_ascii=False,
                indent=2,
            )

        return


app = typer.Typer(help="Reasoning evaluator.", pretty_exceptions_enable=False)


@app.command()
def main(
    name: str = "reasoning",
    model_path: str = "Qwen/Qwen3-VL-4B-Instruct",
    anomaly: bool = False,
    bench_json: str = "/root/zhaozy/AnomalyOV_data/jsons/visa_dr.json",
    image_root: str = "/root/zhaozy/AnomalyOV_data/images",
    max_new_tokens: int = 128,
    limit: int = 0,  # 0 means all samples
    bf16: bool = False,
    bertscore_model_type: str = "",
    bertscore_batch_size: int = 64,
):
    result_dir = ensure_result_dir(name)
    cache = JsonlAppendCache(result_dir / "cache.jsonl")

    model, processor, device = load_model_and_processor(model_path, bf16, anomaly=anomaly)

    with open(bench_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    if limit > 0:
        data = data[:limit]

    image_root_path = Path(image_root)
    metrics = MetricsCalculator()

    for sample_idx, sample in enumerate(tqdm(data, desc="Reasoning")):
        rel_image = str(sample["image"])
        image_path = image_root_path / rel_image
        questions = sample.get("questions", [])
        refs = sample.get("answers", [])
        questions_str = [str(q) for q in questions]

        cache_record = cache.get_or_run_record(
            infer_fn=lambda ip=image_path, qs=questions_str: {
                "conversation": generate_multi_turn(
                    model,
                    processor,
                    ip,
                    qs,
                    max_new_tokens,
                    device,
                    anomaly=anomaly,
                )
            }
        )

        conversation = cache_record["conversation"]
        pred_answers = [str(turn["output"]) for turn in conversation]
        metrics.update(sample_idx, rel_image, questions, refs, pred_answers)

    metrics.save(
        result_dir,
        bertscore_model_type,
        bertscore_batch_size,
        device,
    )


if __name__ == "__main__":
    app()

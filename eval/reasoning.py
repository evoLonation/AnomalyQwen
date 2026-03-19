#!/usr/bin/env python3
import json
from pathlib import Path
import sys
from typing import Any, Optional
import bert_score

import typer
from tqdm import tqdm

from eval.common import (
    JsonlAppendCache,
    ensure_result_dir,
    generate_one,
    load_model_and_processor,
)

def compute_bertscore_f1(
    preds: list[str],
    refs: list[str],
    device: str,
    model_type: Optional[str],
    batch_size: int,
) -> list[float]:

    kwargs: dict[str, Any] = {
        "lang": "en",
        "batch_size": batch_size,
        "verbose": False,
        "device": "cuda" if device == "cuda" else "cpu",
    }
    if model_type:
        kwargs["model_type"] = model_type

    _, _, f1 = bert_score.score(preds, refs, **kwargs)
    return [float(x) for x in f1]

app = typer.Typer(help="Reasoning evaluator.", pretty_exceptions_enable=False)


@app.command()
def main(
    model_path: Path = typer.Option(..., exists=True, file_okay=False),
    bench_json: Path = typer.Option(..., exists=True),
    image_root: Path = typer.Option(..., exists=True, file_okay=False),
    name: str = typer.Option("visa_dr_reasoning"),
    max_new_tokens: int = typer.Option(128),
    limit: int = typer.Option(0, help="0 means all samples"),
    bf16: bool = typer.Option(False),
    bertscore_model_type: str = typer.Option(""),
    bertscore_batch_size: int = typer.Option(64),
):
    result_dir = ensure_result_dir(name)
    cache = JsonlAppendCache(result_dir / "cache.json")

    model, processor, device = load_model_and_processor(model_path, bf16)

    with open(bench_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    if limit > 0:
        data = data[:limit]

    outputs: list[dict[str, Any]] = []
    bertscore_preds: list[str] = []
    bertscore_refs: list[str] = []
    bertscore_locs: list[tuple[int, int]] = []

    for sample_idx, sample in enumerate(tqdm(data, desc="Reasoning eval")):
        rel_image = str(sample["image"])
        image_path = image_root / rel_image
        questions = sample.get("questions", [])
        refs = sample.get("answers", [])

        pred_answers: list[str] = []
        for i, q in enumerate(questions):
            question = str(q)
            resp = cache.get_or_run(
                eval_name=name,
                task="reasoning",
                sample_index=sample_idx,
                category="visa_dr",
                question=question,
                infer_fn=lambda ip=image_path, qq=question: generate_one(
                    model, processor, ip, qq, max_new_tokens, device
                ),
            )
            pred_answers.append(resp)
            if i < len(refs):
                bertscore_preds.append(resp)
                bertscore_refs.append(str(refs[i]))
                bertscore_locs.append((sample_idx, i))

        outputs.append(
            {
                "index": sample.get("index", sample_idx),
                "image": rel_image,
                "questions": questions,
                "ref_answers": refs,
                "pred_answers": pred_answers,
                "bertscore_f1": [None] * len(questions),
            }
        )

    summary: dict[str, Any] = {
        "task": "reasoning",
        "n_samples": len(outputs),
        "n_turns": len(bertscore_preds),
    }

    if bertscore_preds:
        try:
            bertscore_f1 = compute_bertscore_f1(
                preds=bertscore_preds,
                refs=bertscore_refs,
                device=device,
                model_type=bertscore_model_type or None,
                batch_size=bertscore_batch_size,
            )
            for (sample_i, turn_i), value in zip(bertscore_locs, bertscore_f1):
                outputs[sample_i]["bertscore_f1"][turn_i] = value
            summary["reasoning_avg_bertscore_f1"] = sum(bertscore_f1) / len(
                bertscore_f1
            )
        except ImportError:
            summary["reasoning_avg_bertscore_f1"] = None
            summary["bertscore_note"] = "bert-score is not installed"
        except Exception as e:
            summary["reasoning_avg_bertscore_f1"] = None
            summary["bertscore_note"] = f"bertscore failed: {e}"

    with open(result_dir / "reasoning_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {"summary": summary, "samples": outputs}, f, ensure_ascii=False, indent=2
        )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved to: {result_dir}")


if __name__ == "__main__":
    app()

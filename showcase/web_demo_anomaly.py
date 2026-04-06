from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image as PILImage

from common.image import Image
from common.image_tool import draw_bbox
from showcase.model_runtime import (
    LoadedModel,
    ModelSpec,
    generate_single_turn,
    load_model_bundle,
    parse_localization_output,
    unload_model_bundle,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Anomaly demo for baseline/ours comparison.")
    parser.add_argument("--baseline-model-path", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--reasoning-ours-model-path", default="output/qwen3vl-4b-anomalyov-stage2")
    parser.add_argument("--reasoning-ours-base-model-path", default="output/qwen3vl-4b-anomalyov-stage1")
    parser.add_argument("--localization-ours-model-path", default="output/grpo_single_box2")
    parser.add_argument("--localization-ours-base-model-path", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--showcase-manifest", default="assets/showcase/manifest.json")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--no-bf16", dest="bf16", action="store_false")
    parser.add_argument("--attn-implementation", default="flash_attention_2")
    return parser.parse_args()


def _load_manifest(path: str) -> dict[str, list[dict[str, Any]]]:
    manifest_path = Path(path)
    if not manifest_path.exists():
        return {"reasoning": [], "localization": []}
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        "reasoning": list(payload.get("reasoning", [])),
        "localization": list(payload.get("localization", [])),
    }


def _render_box_preview(
    image_path: str,
    boxes: list[list[float]],
) -> PILImage.Image:
    image = Image.from_path(Path(image_path)).to_rgb()
    for box in boxes:
        image = draw_bbox(image, box, color=(255, 0, 0), thickness=3)
    return image.pil()


class ModelManager:
    def __init__(self, *, bf16: bool, attn_implementation: str):
        self._bf16 = bf16
        self._attn_implementation = attn_implementation
        self._current_key: str | None = None
        self._current_bundle: LoadedModel | None = None

    def load(self, key: str, spec: ModelSpec) -> LoadedModel:
        if self._current_key == key and self._current_bundle is not None:
            return self._current_bundle
        unload_model_bundle(self._current_bundle)
        self._current_bundle = load_model_bundle(
            spec,
            bf16=self._bf16,
            attn_implementation=self._attn_implementation,
        )
        self._current_key = key
        return self._current_bundle

    def close(self) -> None:
        unload_model_bundle(self._current_bundle)
        self._current_bundle = None
        self._current_key = None


def _build_app(args: argparse.Namespace) -> gr.Blocks:
    manifest = _load_manifest(args.showcase_manifest)
    reasoning_cases = {item["id"]: item for item in manifest["reasoning"]}
    localization_cases = {item["id"]: item for item in manifest["localization"]}

    reasoning_case_ids = list(reasoning_cases.keys())
    localization_case_ids = list(localization_cases.keys())

    manager = ModelManager(
        bf16=args.bf16,
        attn_implementation=args.attn_implementation,
    )

    specs = {
        "reasoning:baseline": ModelSpec(
            display_name="baseline",
            model_path=args.baseline_model_path,
            task_type="reasoning",
        ),
        "reasoning:ours": ModelSpec(
            display_name="ours",
            model_path=args.reasoning_ours_model_path,
            base_model_path=args.reasoning_ours_base_model_path,
            is_custom_anomaly=True,
            enable_anomaly_expert=True,
            task_type="reasoning",
        ),
        "localization:baseline": ModelSpec(
            display_name="baseline",
            model_path=args.baseline_model_path,
            task_type="localization",
        ),
        "localization:ours": ModelSpec(
            display_name="ours",
            model_path=args.localization_ours_model_path,
            base_model_path=args.localization_ours_base_model_path,
            task_type="localization",
        ),
    }

    def reasoning_case_payload(case_id: str | None) -> tuple[str | None, dict[str, Any] | None]:
        if not case_id or case_id not in reasoning_cases:
            return None, None
        case = reasoning_cases[case_id]
        return case["image_path"], case

    def localization_case_payload(case_id: str | None) -> tuple[str | None, dict[str, Any] | None]:
        if not case_id or case_id not in localization_cases:
            return None, None
        case = localization_cases[case_id]
        return case["image_path"], case

    def on_reasoning_case_change(case_id: str | None):
        image_path, case = reasoning_case_payload(case_id)
        if case is None:
            return (
                None,
                gr.update(choices=[], value=None),
                "",
                "",
                "",
            )
        questions = [str(item) for item in case["questions"]]
        idx = int(case.get("selected_question_index", 0))
        idx = max(0, min(idx, len(questions) - 1))
        selected_question = questions[idx]
        selected_reference = str(case["references"][idx]) if case.get("references") else ""
        return (
            image_path,
            gr.update(choices=questions, value=selected_question),
            "",
            selected_reference,
            str(case.get("notes", "")),
        )

    def on_reasoning_question_change(case_id: str | None, question: str | None):
        _, case = reasoning_case_payload(case_id)
        if case is None or not question:
            return ""
        questions = [str(item) for item in case["questions"]]
        references = [str(item) for item in case.get("references", [])]
        if question in questions:
            idx = questions.index(question)
            if idx < len(references):
                return references[idx]
        return ""

    def run_reasoning(
        model_choice: str,
        case_id: str | None,
        image_path: str | None,
        question_choice: str | None,
        custom_question: str,
        max_new_tokens: int,
    ):
        final_image = image_path
        _, case = reasoning_case_payload(case_id)
        if not final_image and case is not None:
            final_image = str(case["image_path"])
        if not final_image:
            raise gr.Error("请先选择样例或上传图片。")

        final_question = custom_question.strip() or (question_choice or "")
        if not final_question:
            raise gr.Error("请输入问题，或从预置问题中选择一个。")

        key = f"reasoning:{model_choice}"
        bundle = manager.load(key, specs[key])
        answer = generate_single_turn(
            bundle,
            final_image,
            final_question,
            max_new_tokens=max_new_tokens,
        )
        reference_text = on_reasoning_question_change(case_id, final_question)
        model_info = (
            f"当前模型: {bundle.spec.display_name}\n"
            f"model_path: {bundle.resolved_model_path}\n"
            f"base_model_path: {bundle.resolved_base_model_path or '-'}\n"
            f"is_adapter: {bundle.is_adapter}"
        )
        return answer, reference_text, model_info

    def on_localization_case_change(case_id: str | None):
        image_path, case = localization_case_payload(case_id)
        if case is None:
            return None, "", "", None
        gt_bboxes = [list(map(float, box)) for box in case.get("gt_bboxes", [])]
        gt_preview = _render_box_preview(image_path, gt_bboxes) if gt_bboxes else None
        return image_path, str(case.get("prompt", "")), str(case.get("notes", "")), gt_preview

    def run_localization(
        model_choice: str,
        case_id: str | None,
        image_path: str | None,
        prompt: str,
        max_new_tokens: int,
    ):
        final_image = image_path
        _, case = localization_case_payload(case_id)
        if not final_image and case is not None:
            final_image = str(case["image_path"])
        if not final_image:
            raise gr.Error("请先选择样例或上传图片。")
        final_prompt = prompt.strip()
        if not final_prompt:
            raise gr.Error("请输入定位 prompt。")

        key = f"localization:{model_choice}"
        bundle = manager.load(key, specs[key])
        raw_output = generate_single_turn(
            bundle,
            final_image,
            final_prompt,
            max_new_tokens=max_new_tokens,
        )
        pred_boxes = parse_localization_output(raw_output)
        pred_preview = _render_box_preview(final_image, pred_boxes)

        gt_preview = None
        if case is not None and str(case["image_path"]) == str(final_image):
            gt_bboxes = [list(map(float, box)) for box in case.get("gt_bboxes", [])]
            if gt_bboxes:
                gt_preview = _render_box_preview(final_image, gt_bboxes)

        model_info = (
            f"当前模型: {bundle.spec.display_name}\n"
            f"model_path: {bundle.resolved_model_path}\n"
            f"base_model_path: {bundle.resolved_base_model_path or '-'}\n"
            f"is_adapter: {bundle.is_adapter}\n"
            f"parsed_boxes: {len(pred_boxes)}"
        )
        return raw_output, pred_preview, gt_preview, model_info

    with gr.Blocks(title="Qwen3-VL Anomaly Demo") as demo:
        gr.Markdown(
            """
            # Qwen3-VL 异常项目 Demo
            使用同一张图片在 `baseline` 和 `ours` 间切换，分别展示异常推理与异常定位效果。
            """
        )

        with gr.Tab("异常推理"):
            with gr.Row():
                with gr.Column(scale=1):
                    reasoning_model_choice = gr.Dropdown(
                        label="模型选择",
                        choices=["baseline", "ours"],
                        value="ours",
                    )
                    reasoning_case_choice = gr.Dropdown(
                        label="预置案例",
                        choices=reasoning_case_ids,
                        value=reasoning_case_ids[0] if reasoning_case_ids else None,
                    )
                    reasoning_image = gr.Image(
                        label="图片",
                        type="filepath",
                    )
                    reasoning_question_choice = gr.Dropdown(
                        label="预置问题",
                        choices=[],
                        value=None,
                    )
                    reasoning_custom_question = gr.Textbox(
                        label="自定义问题",
                        placeholder="如为空，则使用上面的预置问题。",
                        lines=3,
                    )
                    reasoning_max_tokens = gr.Slider(
                        label="最大生成长度",
                        minimum=32,
                        maximum=512,
                        step=32,
                        value=192,
                    )
                    reasoning_run = gr.Button("开始推理", variant="primary")
                with gr.Column(scale=1):
                    reasoning_notes = gr.Textbox(label="案例说明", lines=3, interactive=False)
                    reasoning_reference = gr.Textbox(label="参考答案", lines=5, interactive=False)
                    reasoning_answer = gr.Textbox(label="模型回答", lines=10, interactive=False)
                    reasoning_model_info = gr.Textbox(label="模型解析信息", lines=5, interactive=False)

        with gr.Tab("异常定位"):
            with gr.Row():
                with gr.Column(scale=1):
                    localization_model_choice = gr.Dropdown(
                        label="模型选择",
                        choices=["baseline", "ours"],
                        value="ours",
                    )
                    localization_case_choice = gr.Dropdown(
                        label="预置案例",
                        choices=localization_case_ids,
                        value=localization_case_ids[0] if localization_case_ids else None,
                    )
                    localization_image = gr.Image(label="图片", type="filepath")
                    localization_prompt = gr.Textbox(
                        label="定位 Prompt",
                        lines=3,
                    )
                    localization_max_tokens = gr.Slider(
                        label="最大生成长度",
                        minimum=32,
                        maximum=256,
                        step=32,
                        value=128,
                    )
                    localization_run = gr.Button("开始定位", variant="primary")
                    localization_notes = gr.Textbox(label="案例说明", lines=3, interactive=False)
                with gr.Column(scale=1):
                    localization_raw_output = gr.Textbox(label="原始输出", lines=8, interactive=False)
                    localization_model_info = gr.Textbox(label="模型解析信息", lines=5, interactive=False)
                with gr.Column(scale=1):
                    localization_pred_preview = gr.Image(label="预测框可视化", type="pil")
                    localization_gt_preview = gr.Image(label="GT 对照图", type="pil")

        reasoning_case_choice.change(
            on_reasoning_case_change,
            inputs=[reasoning_case_choice],
            outputs=[
                reasoning_image,
                reasoning_question_choice,
                reasoning_custom_question,
                reasoning_reference,
                reasoning_notes,
            ],
        )
        reasoning_question_choice.change(
            on_reasoning_question_change,
            inputs=[reasoning_case_choice, reasoning_question_choice],
            outputs=[reasoning_reference],
        )
        reasoning_run.click(
            run_reasoning,
            inputs=[
                reasoning_model_choice,
                reasoning_case_choice,
                reasoning_image,
                reasoning_question_choice,
                reasoning_custom_question,
                reasoning_max_tokens,
            ],
            outputs=[reasoning_answer, reasoning_reference, reasoning_model_info],
        )

        localization_case_choice.change(
            on_localization_case_change,
            inputs=[localization_case_choice],
            outputs=[
                localization_image,
                localization_prompt,
                localization_notes,
                localization_gt_preview,
            ],
        )
        localization_run.click(
            run_localization,
            inputs=[
                localization_model_choice,
                localization_case_choice,
                localization_image,
                localization_prompt,
                localization_max_tokens,
            ],
            outputs=[
                localization_raw_output,
                localization_pred_preview,
                localization_gt_preview,
                localization_model_info,
            ],
        )

        demo.load(
            on_reasoning_case_change,
            inputs=[reasoning_case_choice],
            outputs=[
                reasoning_image,
                reasoning_question_choice,
                reasoning_custom_question,
                reasoning_reference,
                reasoning_notes,
            ],
        )
        demo.load(
            on_localization_case_change,
            inputs=[localization_case_choice],
            outputs=[
                localization_image,
                localization_prompt,
                localization_notes,
                localization_gt_preview,
            ],
        )

        demo.unload(fn=manager.close)
    return demo


def main() -> None:
    args = _parse_args()
    demo = _build_app(args)
    demo.queue().launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
        inbrowser=False,
    )


if __name__ == "__main__":
    main()

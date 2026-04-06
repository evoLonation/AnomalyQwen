from __future__ import annotations

import json
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import bert_score
import torch
import typer
from PIL import Image as PILImage
from PIL import ImageColor, ImageDraw, ImageFont, ImageOps

from common.image import Image
from common.image_tool import draw_bbox
from common.localization import DEFAULT_LOCALIZATION_PROMPTS, match_boxes_at_threshold
from showcase.model_runtime import (
    ModelSpec,
    generate_multi_turn,
    generate_single_turn,
    load_model_bundle,
    parse_localization_output,
    unload_model_bundle,
)

app = typer.Typer(pretty_exceptions_enable=False)

SHOWCASE_DIR = Path("assets/showcase")
DEFAULT_REASONING_CANDIDATE = "VisA/pipe_fryum/Data/Images/Anomaly/043.JPG"
DEFAULT_LOCALIZATION_CANDIDATE = (
    "/root/zhaozy/mvtec_anomaly_detection/bottle/test/contamination/007.png"
)


@dataclass(slots=True)
class ReasoningCase:
    image_rel: str
    image_abs: str
    questions: list[str]
    references: list[str]
    baseline_answers: list[str]
    ours_answers: list[str]
    baseline_scores: list[float]
    ours_scores: list[float]
    selected_question_index: int
    avg_gain: float
    selection_reason: str


@dataclass(slots=True)
class LocalizationCase:
    image_path: str
    prompt: str
    gt_bboxes: list[list[float]]
    baseline_text: str
    ours_text: str
    baseline_boxes: list[list[float]]
    ours_boxes: list[list[float]]
    baseline_best_iou: float
    ours_best_iou: float
    baseline_tp: int
    baseline_fp: int
    baseline_fn: int
    ours_tp: int
    ours_fp: int
    ours_fn: int
    selection_reason: str


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(path.as_posix(), size=size)
    return ImageFont.load_default()


def _wrap(text: str, width: int) -> str:
    cleaned = " ".join(text.strip().split())
    return "\n".join(textwrap.wrap(cleaned, width=width))


def _wrap_lines(text: str, width: int) -> list[str]:
    cleaned = " ".join(_clean_display_text(text).strip().split())
    if not cleaned:
        return [""]
    lines = textwrap.wrap(
        cleaned,
        width=width,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return lines or [cleaned]


def _clean_display_text(text: str) -> str:
    return (
        text.replace("```json", " ")
        .replace("```", " ")
        .replace("###", " ")
        .replace("**", "")
    )


def _truncate_lines(lines: list[str], max_lines: int | None) -> list[str]:
    if max_lines is None or len(lines) <= max_lines:
        return lines
    trimmed = lines[:max_lines]
    last_line = trimmed[-1].rstrip(" .")
    trimmed[-1] = f"{last_line} ..."
    return trimmed


def _line_height(font: ImageFont.ImageFont | ImageFont.FreeTypeFont) -> int:
    box = font.getbbox("Ag")
    return int(box[3] - box[1])


def _text_block_height(
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    line_count: int,
    *,
    spacing: int,
) -> int:
    return max(1, line_count) * _line_height(font) + max(0, line_count - 1) * spacing


def _max_box_area(boxes: list[list[float]]) -> float:
    return max(
        (max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]) for box in boxes),
        default=0.0,
    )


def _draw_card(
    draw: ImageDraw.ImageDraw,
    bounds: tuple[int, int, int, int],
    *,
    header: str,
    lines: list[str],
    border_color: str,
    header_font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    body_font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    header_fill: str | None = None,
    body_fill: str = "#241F1A",
    fill: str = "#FBF8F2",
    spacing: int = 6,
) -> None:
    x0, y0, x1, y1 = bounds
    draw.rounded_rectangle(
        bounds,
        radius=18,
        fill=fill,
        outline=border_color,
        width=3,
    )
    draw.text((x0 + 20, y0 + 18), header, fill=header_fill or border_color, font=header_font)
    draw.multiline_text(
        (x0 + 20, y0 + 56),
        "\n".join(lines),
        fill=body_fill,
        font=body_font,
        spacing=spacing,
    )


def _resolve_reasoning_image(rel_image: str, image_root: str) -> Path:
    candidates = [
        Path(image_root) / rel_image,
        Path("/root/zhaozy/AnomalyOV_data/images") / rel_image,
        Path("/root/zhaozy") / rel_image,
    ]
    if rel_image.startswith("VisA/"):
        candidates.append(Path("/root/zhaozy/VisA_20220922") / rel_image.removeprefix("VisA/"))
    if rel_image.startswith("MVTecAD/"):
        candidates.append(
            Path("/root/zhaozy/mvtec_anomaly_detection") / rel_image.removeprefix("MVTecAD/")
        )

    for candidate in candidates:
        candidate = candidate.expanduser()
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"cannot resolve reasoning image: {rel_image}")


def _load_reasoning_candidates(
    origin_path: Path,
    sft_path: Path,
    *,
    top_k: int,
) -> list[str]:
    origin = json.loads(origin_path.read_text(encoding="utf-8"))["samples"]
    sft = json.loads(sft_path.read_text(encoding="utf-8"))["samples"]

    rows: list[tuple[float, str]] = []
    for origin_sample, sft_sample in zip(origin, sft, strict=True):
        origin_scores = origin_sample["pred"]["reasoning_turn_bertscore_f1"]
        sft_scores = sft_sample["pred"]["reasoning_turn_bertscore_f1"]
        origin_avg = sum(origin_scores) / max(len(origin_scores), 1)
        sft_avg = sum(sft_scores) / max(len(sft_scores), 1)
        rows.append((float(sft_avg - origin_avg), str(origin_sample["image"])))

    rows.sort(key=lambda item: item[0], reverse=True)
    ordered_images = [image for _, image in rows]
    selected = [DEFAULT_REASONING_CANDIDATE]
    for image in ordered_images:
        if image not in selected:
            selected.append(image)
        if len(selected) >= top_k:
            break
    return selected


def _load_reasoning_bench(bench_json: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(bench_json.read_text(encoding="utf-8"))
    return {str(item["image"]): item for item in payload}


def _bertscore(preds: list[str], refs: list[str]) -> list[float]:
    _, _, f1 = bert_score.score(
        preds,
        refs,
        lang="en",
        verbose=False,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    return [float(value) for value in f1]


def _choose_reasoning_case(
    candidates: list[str],
    bench_map: dict[str, dict[str, Any]],
    *,
    reasoning_baseline: ModelSpec,
    reasoning_ours: ModelSpec,
    image_root: str,
    max_new_tokens: int,
) -> ReasoningCase:
    baseline_bundle = load_model_bundle(reasoning_baseline)
    ours_bundle = load_model_bundle(reasoning_ours)
    best_case: ReasoningCase | None = None

    try:
        for candidate in candidates:
            sample = bench_map[candidate]
            questions = [str(item) for item in sample["questions"]]
            references = [str(item) for item in sample["answers"]]
            image_path = _resolve_reasoning_image(candidate, image_root)

            baseline_answers = generate_multi_turn(
                baseline_bundle,
                image_path,
                questions,
                max_new_tokens=max_new_tokens,
            )
            ours_answers = generate_multi_turn(
                ours_bundle,
                image_path,
                questions,
                max_new_tokens=max_new_tokens,
            )
            baseline_scores = _bertscore(baseline_answers, references)
            ours_scores = _bertscore(ours_answers, references)
            per_turn_gains = [
                ours_score - baseline_score
                for baseline_score, ours_score in zip(
                    baseline_scores,
                    ours_scores,
                    strict=True,
                )
            ]
            selected_question_index = max(
                range(len(per_turn_gains)),
                key=lambda idx: per_turn_gains[idx],
            )
            avg_gain = sum(per_turn_gains) / max(len(per_turn_gains), 1)
            current_case = ReasoningCase(
                image_rel=candidate,
                image_abs=image_path.as_posix(),
                questions=questions,
                references=references,
                baseline_answers=baseline_answers,
                ours_answers=ours_answers,
                baseline_scores=baseline_scores,
                ours_scores=ours_scores,
                selected_question_index=selected_question_index,
                avg_gain=float(avg_gain),
                selection_reason=(
                    f"selected from shortlist; avg bertscore gain={avg_gain:.4f}, "
                    f"best turn={selected_question_index}"
                ),
            )

            if best_case is None or current_case.avg_gain > best_case.avg_gain:
                best_case = current_case
            if current_case.avg_gain > 0:
                if candidate == DEFAULT_REASONING_CANDIDATE or best_case is current_case:
                    return current_case
        if best_case is None:
            raise RuntimeError("no reasoning candidates available")
        return best_case
    finally:
        unload_model_bundle(ours_bundle)
        unload_model_bundle(baseline_bundle)


def _load_localization_candidates(
    origin_path: Path,
    sft_path: Path,
    *,
    top_k: int,
) -> list[dict[str, Any]]:
    origin = json.loads(origin_path.read_text(encoding="utf-8"))
    sft = json.loads(sft_path.read_text(encoding="utf-8"))

    rows: list[tuple[int, float, dict[str, Any]]] = []
    for origin_sample, sft_sample in zip(origin, sft, strict=True):
        if not bool(origin_sample["gt"]):
            continue
        gain = float(sft_sample["best_iou"]) - float(origin_sample["best_iou"])
        tp_flip = int(sft_sample["tp"] > 0) - int(origin_sample["tp"] > 0)
        rows.append((tp_flip, gain, origin_sample))

    rows.sort(key=lambda item: (item[0], item[1]), reverse=True)

    selected: list[dict[str, Any]] = []
    for _, _, sample in rows:
        if sample["image_path"] == DEFAULT_LOCALIZATION_CANDIDATE:
            selected.insert(0, sample)
        elif len(selected) < top_k:
            selected.append(sample)
        if len(selected) >= top_k and any(
            item["image_path"] == DEFAULT_LOCALIZATION_CANDIDATE for item in selected
        ):
            break

    if not any(item["image_path"] == DEFAULT_LOCALIZATION_CANDIDATE for item in selected):
        preferred = next(
            (sample for _, _, sample in rows if sample["image_path"] == DEFAULT_LOCALIZATION_CANDIDATE),
            None,
        )
        if preferred is not None:
            selected.insert(0, preferred)
    return selected[:top_k]


def _choose_localization_case(
    candidates: list[dict[str, Any]],
    *,
    localization_baseline: ModelSpec,
    localization_ours: ModelSpec,
    max_new_tokens: int,
) -> LocalizationCase:
    baseline_bundle = load_model_bundle(localization_baseline)
    ours_bundle = load_model_bundle(localization_ours)
    best_case: LocalizationCase | None = None
    best_score = float("-inf")

    try:
        for candidate in candidates:
            image_path = str(candidate["image_path"])
            gt_bboxes = [list(map(float, box)) for box in candidate["gt_bboxes"]]
            for prompt_idx, prompt in enumerate(DEFAULT_LOCALIZATION_PROMPTS):
                baseline_text = generate_single_turn(
                    baseline_bundle,
                    image_path,
                    prompt,
                    max_new_tokens=max_new_tokens,
                )
                ours_text = generate_single_turn(
                    ours_bundle,
                    image_path,
                    prompt,
                    max_new_tokens=max_new_tokens,
                )
                baseline_boxes = parse_localization_output(baseline_text)
                ours_boxes = parse_localization_output(ours_text)
                baseline_tp, baseline_fp, baseline_fn, baseline_best_iou = match_boxes_at_threshold(
                    baseline_boxes,
                    gt_bboxes,
                    0.5,
                )
                ours_tp, ours_fp, ours_fn, ours_best_iou = match_boxes_at_threshold(
                    ours_boxes,
                    gt_bboxes,
                    0.5,
                )
                baseline_max_area = _max_box_area(baseline_boxes)
                ours_max_area = _max_box_area(ours_boxes)
                score = (
                    (ours_best_iou - baseline_best_iou)
                    + max(0.0, ours_best_iou - 0.5)
                    + (0.50 if baseline_max_area >= 0.5 else 0.0)
                    + (0.15 if not baseline_boxes else 0.0)
                    - (0.25 if ours_max_area >= 0.8 else 0.0)
                )
                current_case = LocalizationCase(
                    image_path=image_path,
                    prompt=prompt,
                    gt_bboxes=gt_bboxes,
                    baseline_text=baseline_text,
                    ours_text=ours_text,
                    baseline_boxes=baseline_boxes,
                    ours_boxes=ours_boxes,
                    baseline_best_iou=float(baseline_best_iou),
                    ours_best_iou=float(ours_best_iou),
                    baseline_tp=baseline_tp,
                    baseline_fp=baseline_fp,
                    baseline_fn=baseline_fn,
                    ours_tp=ours_tp,
                    ours_fp=ours_fp,
                    ours_fn=ours_fn,
                    selection_reason=(
                        "selected from shortlist; "
                        f"prompt_idx={prompt_idx}, baseline_max_area={baseline_max_area:.3f}, "
                        f"ours_max_area={ours_max_area:.3f}, "
                        f"best_iou gain={ours_best_iou - baseline_best_iou:.4f}"
                    ),
                )
                if best_case is None or score > best_score:
                    best_case = current_case
                    best_score = score
                if image_path == DEFAULT_LOCALIZATION_CANDIDATE and score >= 1.2:
                    return current_case
        if best_case is None:
            raise RuntimeError("no localization candidates available")
        return best_case
    finally:
        unload_model_bundle(ours_bundle)
        unload_model_bundle(baseline_bundle)


def _render_reasoning_case(case: ReasoningCase, output_path: Path) -> None:
    width = 1900
    title_font = _font(42, bold=True)
    body_font = _font(24)
    body_bold = _font(26, bold=True)
    small_font = _font(20)

    detail_x = 770
    detail_width = width - detail_x - 48
    selected_idx = case.selected_question_index
    gain = case.ours_scores[selected_idx] - case.baseline_scores[selected_idx]
    avg_base = sum(case.baseline_scores) / max(len(case.baseline_scores), 1)
    avg_ours = sum(case.ours_scores) / max(len(case.ours_scores), 1)

    sections = [
        (
            "Question",
            _truncate_lines(_wrap_lines(case.questions[selected_idx], 70), 3),
            "#1F5C4F",
        ),
        (
            f"Baseline Answer  |  BERTScore F1={case.baseline_scores[selected_idx]:.4f}",
            _truncate_lines(_wrap_lines(case.baseline_answers[selected_idx], 70), 11),
            "#8D3B2F",
        ),
        (
            f"Ours Answer  |  BERTScore F1={case.ours_scores[selected_idx]:.4f}",
            _truncate_lines(_wrap_lines(case.ours_answers[selected_idx], 70), 7),
            "#245A8D",
        ),
        (
            "Reference Answer",
            _truncate_lines(_wrap_lines(case.references[selected_idx], 70), 6),
            "#5A4D7A",
        ),
    ]

    card_layout: list[tuple[str, list[str], str, int]] = []
    y = 156
    for header, lines, color in sections:
        card_height = 84 + _text_block_height(body_font, len(lines), spacing=6)
        card_layout.append((header, lines, color, card_height))
        y += card_height + 20

    summary_text = (
        f"avg baseline={avg_base:.4f} | avg ours={avg_ours:.4f} | "
        f"avg gain={case.avg_gain:.4f} | best turn gain={gain:.4f}"
    )
    summary_lines = _truncate_lines(
        _wrap_lines(summary_text + " | " + case.selection_reason, 118),
        3,
    )
    summary_y = max(y + 8, 900)
    summary_height = 164
    height = summary_y + summary_height + 48
    bg = ImageColor.getrgb("#F4F1E8")
    canvas = PILImage.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(canvas)

    draw.text((48, 32), "Anomaly Reasoning Case", fill="#1A1816", font=title_font)
    draw.text(
        (48, 86),
        f"image: {case.image_rel}",
        fill="#4B463F",
        font=small_font,
    )

    image = PILImage.open(case.image_abs).convert("RGB")
    image = ImageOps.contain(image, (680, 680))
    canvas.paste(image, (48, 156))

    detail_x = 770
    detail_width = width - detail_x - 48
    y = 156
    for header, lines, color, card_height in card_layout:
        _draw_card(
            draw,
            (detail_x, y, detail_x + detail_width, y + card_height),
            header=header,
            lines=lines,
            border_color=color,
            header_font=body_bold,
            body_font=body_font,
        )
        y += card_height + 20

    draw.rounded_rectangle(
        (48, summary_y, width - 48, summary_y + summary_height),
        radius=18,
        fill="#FBF8F2",
        outline="#1A1816",
        width=2,
    )
    draw.text((72, summary_y + 28), "Summary", fill="#1A1816", font=body_bold)
    draw.multiline_text(
        (220, summary_y + 28),
        "\n".join(summary_lines),
        fill="#241F1A",
        font=body_font,
        spacing=6,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def _render_demo_preview(case: ReasoningCase, output_path: Path) -> None:
    width = 1700
    height = 1420
    canvas = PILImage.new("RGB", (width, height), "#ECE8DF")
    draw = ImageDraw.Draw(canvas)

    title_font = _font(36, bold=True)
    body_font = _font(22)
    body_bold = _font(24, bold=True)
    ui_font = _font(20)

    draw.rounded_rectangle((24, 24, width - 24, height - 24), radius=24, fill="#FAF7F0", outline="#D9D2C7", width=2)
    draw.text((48, 42), "Qwen3-VL Anomaly Demo Preview", fill="#191713", font=title_font)

    draw.rounded_rectangle((48, 102, width - 48, 160), radius=16, fill="#1E4D6B")
    draw.text((72, 118), "Reasoning", fill="#FFFFFF", font=body_bold)
    draw.text((250, 120), "Model: ours", fill="#E6F0F8", font=ui_font)
    draw.text((420, 120), "Preset: reasoning_case_1", fill="#E6F0F8", font=ui_font)

    draw.rounded_rectangle((48, 188, 640, 962), radius=18, fill="#F2EEE6", outline="#D5CDBF")
    image = PILImage.open(case.image_abs).convert("RGB")
    image = ImageOps.contain(image, (544, 544))
    canvas.paste(image, (72, 218))
    draw.text((72, 780), "Image Input", fill="#3C372F", font=body_bold)
    draw.multiline_text((72, 816), _wrap(case.image_rel, 36), fill="#514A41", font=ui_font, spacing=5)
    draw.text((72, 892), "Case Notes", fill="#3C372F", font=body_bold)
    draw.multiline_text(
        (72, 928),
        _wrap(
            "A full multi-turn dialogue from the selected VisA reasoning example. "
            "The panel shows the final model response for each user question.",
            38,
        ),
        fill="#514A41",
        font=ui_font,
        spacing=5,
    )

    right_x0 = 680
    right_x1 = width - 48
    draw.rounded_rectangle((right_x0, 188, right_x1, height - 72), radius=18, fill="#FFFFFF", outline="#D5CDBF")
    draw.text((right_x0 + 24, 210), "Dialogue", fill="#1A1816", font=body_bold)

    bubble_spacing = 16
    bubble_y = 258
    bubble_width = right_x1 - right_x0 - 48
    for turn_id, (question, answer) in enumerate(zip(case.questions, case.ours_answers, strict=True), start=1):
        user_lines = _truncate_lines(_wrap_lines(question, 54), 4)
        user_height = 62 + _text_block_height(body_font, len(user_lines), spacing=6)
        user_bounds = (right_x0 + 24, bubble_y, right_x0 + 24 + bubble_width - 110, bubble_y + user_height)
        _draw_card(
            draw,
            user_bounds,
            header=f"User · Turn {turn_id}",
            lines=user_lines,
            border_color="#235C51",
            header_font=ui_font,
            body_font=body_font,
            fill="#EEF7F3",
        )
        bubble_y += user_height + 10

        assistant_lines = _truncate_lines(_wrap_lines(answer, 58), 6)
        assistant_height = 62 + _text_block_height(body_font, len(assistant_lines), spacing=6)
        assistant_bounds = (
            right_x0 + 120,
            bubble_y,
            right_x1 - 24,
            bubble_y + assistant_height,
        )
        _draw_card(
            draw,
            assistant_bounds,
            header="Assistant",
            lines=assistant_lines,
            border_color="#245A8D",
            header_font=ui_font,
            body_font=body_font,
            fill="#EEF4FB",
        )
        bubble_y += assistant_height + bubble_spacing

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def _render_localization_panel(
    image_path: str,
    bboxes: list[list[float]],
    title: str,
    subtitle: str,
) -> PILImage.Image:
    image = Image.from_path(Path(image_path)).to_rgb()
    for bbox in bboxes:
        image = draw_bbox(image, bbox, color=(255, 0, 0), thickness=3)
    panel = ImageOps.contain(image.pil(), (520, 520))
    canvas = PILImage.new("RGB", (560, 660), "#FBF8F2")
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((8, 8, 552, 652), radius=18, fill="#FBF8F2", outline="#CFC8BB", width=2)
    canvas.paste(panel, (20, 96))
    draw.text((20, 24), title, fill="#1A1816", font=_font(30, bold=True))
    draw.multiline_text((20, 58), _wrap(subtitle, 34), fill="#4F483F", font=_font(18), spacing=4)
    return canvas


def _localization_subtitle(best_iou: float, boxes: list[list[float]]) -> str:
    if not boxes:
        return "No valid box"
    return f"best IoU={best_iou:.4f} | pred boxes={len(boxes)}"


def _render_localization_case(case: LocalizationCase, output_path: Path) -> None:
    gt_panel = _render_localization_panel(
        case.image_path,
        case.gt_bboxes,
        "GT",
        f"boxes={len(case.gt_bboxes)}",
    )
    baseline_panel = _render_localization_panel(
        case.image_path,
        case.baseline_boxes,
        "Baseline Pred",
        _localization_subtitle(case.baseline_best_iou, case.baseline_boxes),
    )
    ours_panel = _render_localization_panel(
        case.image_path,
        case.ours_boxes,
        "Ours Pred",
        _localization_subtitle(case.ours_best_iou, case.ours_boxes),
    )

    canvas = PILImage.new("RGB", (1760, 900), "#F4F1E8")
    draw = ImageDraw.Draw(canvas)
    draw.text((36, 24), "Anomaly Localization Case", fill="#1A1816", font=_font(40, bold=True))
    draw.text((36, 76), case.image_path, fill="#4B463F", font=_font(18))
    canvas.paste(gt_panel, (36, 120))
    canvas.paste(baseline_panel, (618, 120))
    canvas.paste(ours_panel, (1200, 120))
    summary_text = (
        f"Prompt: {case.prompt} "
        f"Baseline stays coarse with IoU {case.baseline_best_iou:.4f}, "
        f"while ours aligns closely to the defect region with IoU {case.ours_best_iou:.4f}."
    )
    summary_lines = _truncate_lines(_wrap_lines(summary_text, 132), 3)
    draw.rounded_rectangle(
        (36, 806, 1724, 872),
        radius=16,
        fill="#FBF8F2",
        outline="#CFC8BB",
        width=2,
    )
    draw.multiline_text(
        (56, 824),
        "\n".join(summary_lines),
        fill="#322D27",
        font=_font(18),
        spacing=4,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


@app.command()
def main(
    reasoning_baseline_model_path: str = "Qwen/Qwen3-VL-4B-Instruct",
    reasoning_ours_model_path: str = "output/qwen3vl-4b-anomalyov-stage2",
    reasoning_ours_base_model_path: str = "output/qwen3vl-4b-anomalyov-stage1",
    localization_baseline_model_path: str = "Qwen/Qwen3-VL-4B-Instruct",
    localization_ours_model_path: str = "output/grpo_single_box2",
    localization_ours_base_model_path: str = "Qwen/Qwen3-VL-4B-Instruct",
    visa_bench_json: str = "/root/zhaozy/AnomalyOV_data/jsons/visa_dr.json",
    image_root: str = "/root/zhaozy/AnomalyOV_data/images",
    reasoning_origin_result: str = "result/output/origin.json",
    reasoning_sft_result: str = "result/output/sft.json",
    localization_origin_result: str = "result/localization_origin_mvtecad/localization_predictions.json",
    localization_sft_result: str = "result/localization_sft_mvtecad/localization_predictions.json",
    top_k: int = 20,
    max_new_tokens_reasoning: int = 192,
    max_new_tokens_localization: int = 128,
):
    reasoning_candidates = _load_reasoning_candidates(
        Path(reasoning_origin_result),
        Path(reasoning_sft_result),
        top_k=top_k,
    )
    bench_map = _load_reasoning_bench(Path(visa_bench_json))
    reasoning_case = _choose_reasoning_case(
        reasoning_candidates,
        bench_map,
        reasoning_baseline=ModelSpec(
            display_name="baseline",
            model_path=reasoning_baseline_model_path,
            task_type="reasoning",
        ),
        reasoning_ours=ModelSpec(
            display_name="ours",
            model_path=reasoning_ours_model_path,
            base_model_path=reasoning_ours_base_model_path,
            is_custom_anomaly=True,
            enable_anomaly_expert=True,
            task_type="reasoning",
        ),
        image_root=image_root,
        max_new_tokens=max_new_tokens_reasoning,
    )

    localization_candidates = _load_localization_candidates(
        Path(localization_origin_result),
        Path(localization_sft_result),
        top_k=top_k,
    )
    localization_case = _choose_localization_case(
        localization_candidates,
        localization_baseline=ModelSpec(
            display_name="baseline",
            model_path=localization_baseline_model_path,
            task_type="localization",
        ),
        localization_ours=ModelSpec(
            display_name="ours",
            model_path=localization_ours_model_path,
            base_model_path=localization_ours_base_model_path,
            task_type="localization",
        ),
        max_new_tokens=max_new_tokens_localization,
    )

    SHOWCASE_DIR.mkdir(parents=True, exist_ok=True)

    selected_turn = reasoning_case.selected_question_index
    manifest = {
        "reasoning": [
            {
                "id": "reasoning_case_1",
                "title": "VisA pipe_fryum reasoning case",
                "image_path": reasoning_case.image_abs,
                "questions": reasoning_case.questions,
                "references": reasoning_case.references,
                "selected_question_index": selected_turn,
                "notes": (
                    f"baseline turn={reasoning_case.baseline_scores[selected_turn]:.4f}, "
                    f"ours turn={reasoning_case.ours_scores[selected_turn]:.4f}, "
                    f"avg gain={reasoning_case.avg_gain:.4f}"
                ),
            }
        ],
        "localization": [
            {
                "id": "localization_case_1",
                "title": "MVTecAD bottle contamination localization case",
                "image_path": localization_case.image_path,
                "prompt": localization_case.prompt,
                "gt_bboxes": localization_case.gt_bboxes,
                "notes": (
                    f"baseline best_iou={localization_case.baseline_best_iou:.4f}, "
                    f"ours best_iou={localization_case.ours_best_iou:.4f}"
                ),
            }
        ],
    }
    (SHOWCASE_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    (SHOWCASE_DIR / "reasoning_case.json").write_text(
        json.dumps(asdict(reasoning_case), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (SHOWCASE_DIR / "localization_case.json").write_text(
        json.dumps(asdict(localization_case), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    _render_reasoning_case(reasoning_case, SHOWCASE_DIR / "reasoning_case.png")
    _render_demo_preview(reasoning_case, SHOWCASE_DIR / "demo_preview.png")
    _render_localization_case(localization_case, SHOWCASE_DIR / "localization_case.png")

    print(f"showcase assets saved to {SHOWCASE_DIR}")


if __name__ == "__main__":
    app()

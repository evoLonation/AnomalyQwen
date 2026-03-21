import json
import re
from typing import Any

DEFAULT_LOCALIZATION_PROMPTS = [
    "Locate all anomaly regions. Return JSON only, format: {'bboxes': [[x1,y1,x2,y2], ...]}.",
    "Find every defect area and output JSON only as {'bboxes': [[x1,y1,x2,y2], ...]}.",
    "Please output anomaly boxes in strict JSON: {'bboxes': [[x1,y1,x2,y2], ...]}.",
]

def parse_json_bboxes(text: str) -> list[list[float]] | None:
    payload: Any = None
    candidate = text.strip()

    if candidate.startswith("{") or candidate.startswith("["):
        try:
            payload = json.loads(candidate)
        except Exception:
            payload = None

    if payload is None:
        match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", text)
        if match is not None:
            try:
                payload = json.loads(match.group(1))
            except Exception:
                payload = None

    if payload is None:
        return None

    boxes: Any = payload
    if isinstance(payload, dict):
        if "bboxes" in payload:
            boxes = payload["bboxes"]
        elif "bbox" in payload:
            boxes = payload["bbox"]

    if not isinstance(boxes, list):
        return None

    parsed: list[list[float]] = []
    for box in boxes:
        if not isinstance(box, list) or len(box) != 4:
            continue
        try:
            x1 = float(box[0]) / 1000.0
            y1 = float(box[1]) / 1000.0
            x2 = float(box[2]) / 1000.0
            y2 = float(box[3]) / 1000.0
        except Exception:
            continue
        x1 = max(0.0, min(1.0, x1))
        y1 = max(0.0, min(1.0, y1))
        x2 = max(0.0, min(1.0, x2))
        y2 = max(0.0, min(1.0, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        parsed.append([x1, y1, x2, y2])

    return parsed


def iou_xyxy(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    a_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    b_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = a_area + b_area - inter
    if union <= 0:
        return 0.0
    return inter / union


'''
枚举所有预测框与 GT 框 IoU 对（多对多）。
只保留 IoU >= threshold 的候选对。
按 IoU 从高到低做一对一贪心匹配（一个 pred 只能配一个 gt，一个 gt 只能配一个 pred）。
得到 tp, fp, fn，以及全局 best_iou。
'''
def match_boxes_at_threshold(
    pred_boxes: list[list[float]],
    gt_boxes: list[list[float]],
    threshold: float,
) -> tuple[int, int, int, float]:
    if not gt_boxes:
        return 0, len(pred_boxes), 0, 0.0
    if not pred_boxes:
        return 0, 0, len(gt_boxes), 0.0

    pairs: list[tuple[float, int, int]] = []
    best_iou = 0.0
    for i, pb in enumerate(pred_boxes):
        for j, gb in enumerate(gt_boxes):
            v = iou_xyxy(pb, gb)
            if v > best_iou:
                best_iou = v
            if v >= threshold:
                pairs.append((v, i, j))

    pairs.sort(key=lambda x: x[0], reverse=True)
    used_p: set[int] = set()
    used_g: set[int] = set()
    tp = 0
    for _, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        tp += 1

    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    return tp, fp, fn, best_iou

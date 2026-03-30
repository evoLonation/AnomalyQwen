from dataclasses import dataclass
from pathlib import Path

from common.image import Image
from common.image_tool import draw_bbox

PREDICTION_COLORS: list[tuple[int, int, int]] = [
    (255, 0, 0),
    (0, 0, 255),
    (255, 165, 0),
    (128, 0, 128),
    (0, 206, 209),
    (255, 20, 147),
    (139, 69, 19),
    (70, 130, 180),
]


@dataclass
class BoxVisualizationInfo:
    image_path: str
    gt_box: list[float]
    pred_boxs: list[list[float]]


def save_box_group_visualization(
    records: list[BoxVisualizationInfo],
    output_path: Path,
) -> None:
    if len(records) == 0:
        return

    image = Image.from_path(Path(records[0].image_path)).to_rgb().clone()
    image = draw_bbox(image, records[0].gt_box, color=(0, 255, 0), thickness=3)

    for idx, record in enumerate(records):
        color = PREDICTION_COLORS[idx % len(PREDICTION_COLORS)]
        for pred_box in record.pred_boxs:
            image = draw_bbox(image, pred_box, color=color, thickness=2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)

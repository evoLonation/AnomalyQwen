from abc import ABC, abstractmethod
from dataclasses import dataclass
import sys
from typing import Literal, Type, TypeVar
import numpy as np
from jaxtyping import Float, Bool, Int
from numpy.typing import NDArray
from tqdm import tqdm
import torch
from torcheval.metrics import (
    BinaryAUROC,
    BinaryAUPRC,
)
from torchmetrics.classification import (
    BinaryAUROC as TMBinaryAUROC,
    BinaryAveragePrecision,
)

from sklearn.metrics import auc

from .detector import DetectionResult


@dataclass
class DetectionGroundTruth:
    true_labels: Bool[torch.Tensor, "N"]
    true_masks: Bool[torch.Tensor, "N H W"]


@dataclass
class DetectionMetrics:
    auroc: float
    ap: float
    pixel_auroc: float
    pixel_aupro: float

    def __str__(self):
        return (
            # f"Precision: {self.precision:.4f}, Recall: {self.recall:.4f}, F1-Score: {self.f1_score:.4f}, "
            f"Image-AUROC: {self.auroc:.4f}, Image-AP: {self.ap:.4f}, "
            f"Pixel-AUROC: {self.pixel_auroc:.4f}, Pixel-AUPro: {self.pixel_aupro:.4f}, "
        )


def cal_pro_score_gpu(
    masks: Bool[torch.Tensor, "N H W"],
    amaps: Float[torch.Tensor, "N H W"],
    max_step: int = 200,
    expect_fpr: float = 0.3,
) -> float:
    assert torch.cuda.is_available()
    dev = torch.device("cuda")

    masks_t = masks.to(dev)
    amaps_t = amaps.to(dev)

    min_th, max_th = amaps_t.min(), amaps_t.max()
    ths = torch.linspace(min_th, max_th, max_step, device=dev)
    inverse_masks_t = ~masks_t
    inverse_masks_sum = inverse_masks_t.sum()

    from skimage import measure

    @dataclass
    class RegionProps:
        area: int
        coord_xs: Int[NDArray[np.int_], "N"]
        coord_ys: Int[NDArray[np.int_], "N"]

        def __init__(self, region):
            self.area = region.area
            coords = region.coords
            self.coord_xs, self.coord_ys = coords.T

    mask_regions = [
        [RegionProps(x) for x in measure.regionprops(measure.label(mask))]
        for mask in masks.cpu().numpy()
    ]

    # 用于存储每个块的计算结果
    pros_chunks = []
    fprs_chunks = []

    total_size = 2**30  # 1GB
    # total_size = 4 * total_size  # 4GB
    th_chunk_size = total_size // (
        masks_t.shape[0] * masks_t.shape[1] * masks_t.shape[2] * 4
    )  # 每个float32占4字节
    if th_chunk_size == 0:
        th_chunk_size = 1
    print(f"Threshold chunk size: {th_chunk_size}")
    # 核心优化：按块（chunk）循环处理阈值，避免一次性载入全部
    for th_chunk in tqdm(
        torch.split(ths, th_chunk_size),
        mininterval=0.1 if sys.stdout.isatty() else 10,
    ):
        # th_chunk 是一个小的阈值张量，例如包含 50 个阈值

        # 1. 对当前块进行并行阈值化
        #    中间张量 binary_amaps_t_chunk 的形状为 [N, len(th_chunk), H, W]
        #    其大小远小于之前的 [N, max_step, H, W]，从而节省了显存
        binary_amaps_t_chunk = amaps_t.unsqueeze(1) > th_chunk.view(1, -1, 1, 1)

        # 2. 对当前块并行计算 FPR
        fp_pixels_chunk = torch.logical_and(
            inverse_masks_t.unsqueeze(1), binary_amaps_t_chunk
        ).sum(dim=(0, 2, 3))
        fprs_chunk = fp_pixels_chunk / inverse_masks_sum
        fprs_chunks.append(fprs_chunk)

        # 3. 对当前块并行计算 PRO
        all_region_pros_chunk = []
        for i, regions in enumerate(mask_regions):
            if not regions:
                continue

            binary_amap_i_chunk = binary_amaps_t_chunk[i]
            for region in regions:
                coord_xs_t = torch.from_numpy(region.coord_xs).long().to(dev)
                coord_ys_t = torch.from_numpy(region.coord_ys).long().to(dev)

                tp_pixels_per_th_chunk = binary_amap_i_chunk[
                    :, coord_xs_t, coord_ys_t
                ].sum(dim=1)
                region_pro_chunk = tp_pixels_per_th_chunk / region.area
                all_region_pros_chunk.append(region_pro_chunk.unsqueeze(0))

        if not all_region_pros_chunk:
            pros_chunk = torch.zeros_like(th_chunk)
        else:
            pros_chunk = torch.cat(all_region_pros_chunk, dim=0).mean(dim=0)

        pros_chunks.append(pros_chunk)

    pros = torch.cat(pros_chunks)
    fprs = torch.cat(fprs_chunks)

    # 后处理部分与之前完全相同
    pros, fprs, ths = pros.cpu().numpy(), fprs.cpu().numpy(), ths.cpu().numpy()

    idxes = fprs < expect_fpr
    if not np.any(idxes):
        return 0.0

    fprs = fprs[idxes]
    pros = pros[idxes]

    if fprs.max() == fprs.min():
        return 0.0

    fprs = (fprs - fprs.min()) / (fprs.max() - fprs.min())
    pro_auc = auc(fprs, pros)
    assert isinstance(pro_auc, float)
    return pro_auc


class BaseMetricsCalculator:
    def __init__(
        self,
        device: torch.device,
        cpu: bool = False,
        pixel_metric_bins: int | None = None,
    ):
        self.device = device
        self.pixel_device = torch.device("cpu" if cpu else self.device)
        self.auroc_metric = BinaryAUROC(device=self.device)
        self.ap_metric = BinaryAUPRC(device=self.device)
        self.pixel_metric_bins = pixel_metric_bins
        if self.pixel_metric_bins is None:
            self.pixel_auroc_metric = BinaryAUROC(device=self.pixel_device)
            self.pixel_ap_metric = BinaryAUPRC(device=self.pixel_device)
        else:
            self.pixel_auroc_metric = None
            self.pixel_ap_metric = None
        self.anomaly_maps: list[Float[torch.Tensor, "N H W"]] = []
        self.true_masks: list[Bool[torch.Tensor, "N H W"]] = []
        self.patch_distances_sum = 0.0
        self.patch_distances_num = 0

    def update(self, preds: DetectionResult, gts: DetectionGroundTruth):
        preds.pred_scores = preds.pred_scores.to(self.device)
        preds.anomaly_maps = preds.anomaly_maps.to(self.pixel_device)
        gts.true_labels = gts.true_labels.to(self.device)
        gts.true_masks = gts.true_masks.to(self.pixel_device)

        pred_score = preds.pred_scores
        true_label = gts.true_labels.int()
        self.ap_metric.update(pred_score, true_label)
        self.auroc_metric.update(pred_score, true_label)

        pred_score_pixel = preds.anomaly_maps.flatten()
        true_mask_pixel = gts.true_masks.flatten().int()
        if self.pixel_metric_bins is None:
            assert self.pixel_auroc_metric is not None
            assert self.pixel_ap_metric is not None
            self.pixel_auroc_metric.update(pred_score_pixel, true_mask_pixel)
            self.pixel_ap_metric.update(pred_score_pixel, true_mask_pixel)
        # Store on CPU to reduce GPU memory pressure; compute-time moves back as needed.
        self.anomaly_maps.append(preds.anomaly_maps.detach().cpu())
        self.true_masks.append(gts.true_masks.detach().cpu())

    def compute(self) -> DetectionMetrics:
        auroc = self.auroc_metric.compute().item()
        ap = self.ap_metric.compute().item()
        if self.pixel_metric_bins is None:
            assert self.pixel_auroc_metric is not None
            assert self.pixel_ap_metric is not None
            pixel_auroc = self.pixel_auroc_metric.compute().item()
            pixel_ap = self.pixel_ap_metric.compute().item()
        else:
            pixel_auroc, pixel_ap = self._compute_pixel_metrics_binned()
        anomaly_maps = torch.concat(self.anomaly_maps, dim=0)
        true_masks = torch.concat(self.true_masks, dim=0)
        pixel_aupro = cal_pro_score_gpu(true_masks, anomaly_maps)
        return DetectionMetrics(
            auroc=auroc,
            ap=ap,
            pixel_auroc=pixel_auroc,
            pixel_aupro=pixel_aupro,
        )

    def _compute_pixel_metrics_binned(self) -> tuple[float, float]:
        # print(f"Computing binned pixel metrics with {self.pixel_metric_bins} bins...")
        min_v = float("inf")
        max_v = float("-inf")
        for amap in self.anomaly_maps:
            cur_min = float(amap.min().item())
            cur_max = float(amap.max().item())
            min_v = min(min_v, cur_min)
            max_v = max(max_v, cur_max)

        thresholds = torch.linspace(
            min_v, max_v, self.pixel_metric_bins, device=self.pixel_device
        )
        # print(f"Build {len(thresholds)} thresholds from {min_v} to {max_v}.")
        auroc_metric = TMBinaryAUROC(thresholds=thresholds).to(self.pixel_device)
        ap_metric = BinaryAveragePrecision(
            thresholds=thresholds, normalization=None
        ).to(self.pixel_device)

        with torch.no_grad():
            for amap, mask in tqdm(
                zip(self.anomaly_maps, self.true_masks),
                total=len(self.anomaly_maps),
                mininterval=0.1 if sys.stdout.isatty() else 10,
            ):
                amap_t = amap.to(self.pixel_device, non_blocking=True)
                mask_t = mask.to(self.pixel_device, non_blocking=True).int()
                auroc_metric.update(amap_t.flatten(), mask_t.flatten())
                ap_metric.update(amap_t.flatten(), mask_t.flatten())

        return auroc_metric.compute().item(), ap_metric.compute().item()

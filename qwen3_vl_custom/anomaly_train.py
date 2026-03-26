from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm
import typer
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader

from common.image_size import ImageSize
from data.cached_impl import MVTecAD, RealIAD, VisA
from data.detection_dataset import TensorSample, TensorSampleBatch
from data.detection_dataset import DetectionDataset
from data.mixed import MixedBatchSampler, MixedDataset
from data.transform import Transform
from data.utils import get_dataset_by_name, parse_categories
from qwen3_vl_custom.anomaly_eval import (
    TensorDetector,
    anomaly_detection,
    evaluate_namer,
)
from qwen3_vl_custom.anomaly_expert import (
    DecoupledAnomalyExpert,
    QwenVisualPatchExtractor,
)
from qwen3_vl_custom.detector import DetectionResult
from qwen3_vl_custom.loss import binary_dice_loss, focal_loss
from qwen3_vl_custom.modeling_qwen3_vl import Qwen3VLForConditionalGeneration
from qwen3_vl_custom.processing_qwen3_vl import Qwen3VLProcessor


def append_metrics_jsonl(save_dir: str, payload: dict):
    with open(Path(save_dir) / "history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


@dataclass
class TrainerConfig:
    epochs: int = 5
    lr: float = 1e-4
    weight_decay: float = 1e-4
    dataset: str = "mvtecad"
    image_size: int = 512
    batch_size: int = 4
    save_dir: str = "./output/anomaly_expert_ckpt"
    save_every: int = 1
    lambda_global: float = 1.0
    lambda_local: float = 2.0
    eval_batch_size: int = 4
    seed: int = 42


class ExpertDetector(TensorDetector):
    def __init__(
        self,
        expert: DecoupledAnomalyExpert,
        device: torch.device,
    ):
        super().__init__(name="expert_detector")
        self.expert = expert
        self.device = device
        self.expert.to(device)
        self.expert.eval()

    @torch.no_grad()
    def __call__(self, pixel_values: torch.Tensor, class_name: str) -> DetectionResult:
        global_score, local_pixel_map_scores, _ = self.expert(
            pixel_values.to(self.device)
        )
        # print(global_score)
        return DetectionResult(
            pred_scores=global_score, anomaly_maps=local_pixel_map_scores
        )


class AnomalyExpertTrainer:
    def __init__(
        self,
        model: DecoupledAnomalyExpert,
        optimizer: torch.optim.Optimizer,
        eval_dataset: DetectionDataset,
        eval_categories: list[str],
        device: torch.device,
        config: TrainerConfig,
    ):
        self.model = model
        self.optimizer = optimizer
        self.eval_dataset = eval_dataset
        self.eval_categories = eval_categories
        self.device = device
        self.config = config
        Path(config.save_dir).mkdir(parents=True, exist_ok=True)
        self.model.to(device)
        dataset = get_dataset_by_name(config.dataset)
        # self.dset.filter_categories(parse_categories(categories))
        dataset.filter_categories(["bottle", "cable"])
        self.dataset = MixedDataset(
            dataset,
            Transform.create(
                resize=config.image_size,
                center_crop=ImageSize.square(config.image_size),
            ),
        )

    def build_train_dataloader(self, epoch_i: int):
        sampler = MixedBatchSampler(
            mixed_dataset=self.dataset,
            batch_size=self.config.batch_size,
            category_random=False,
            normal=False,
            seed=self.config.seed + epoch_i,
        )
        return DataLoader(
            self.dataset,
            num_workers=4,
            pin_memory=True,
            collate_fn=TensorSample.collate_fn,
            batch_sampler=sampler,
        )

    def _compute_loss(self, batch: TensorSampleBatch):
        images = batch.images.to(self.device)
        labels = batch.labels.to(self.device).float()
        masks = batch.masks.to(self.device)

        global_score, local_pixel_map, query_tokens = self.model(images)

        global_loss = F.binary_cross_entropy(global_score, labels)

        local_targets = masks.bool()
        local_binary_probs = torch.stack(
            [1.0 - local_pixel_map, local_pixel_map], dim=-1
        ).view(-1, 2)
        local_targets_flat = local_targets.view(-1)

        focal = focal_loss(local_binary_probs, local_targets_flat)
        dice = binary_dice_loss(local_pixel_map, local_targets) + binary_dice_loss(
            1.0 - local_pixel_map, ~local_targets
        )
        # dice = binary_dice_loss(local_pixel_map, local_targets)
        local_loss = focal + dice
        # local_loss = focal
        # local_loss = dice

        query_tokens = F.normalize(query_tokens, dim=-1)
        sim_matrix = torch.matmul(
            query_tokens, query_tokens.transpose(2, 3)
        )  # [B, num_queries, num_queries]
        # 创建对角线为 0，其余为 1 的 Mask，排除自身与自身的相似度
        num_queries = sim_matrix.size(2)
        identity_mask = torch.eye(num_queries, device=self.device).bool()

        # 我们希望不同的 query 越正交越好 (相似度趋近于 0 或负数)
        # 惩罚非对角线上的正向相似度
        off_diagonal_sim = sim_matrix[
            ~identity_mask[None, None, ...].expand(*sim_matrix.shape[:2], -1, -1)
        ]
        diversity_loss = F.relu(off_diagonal_sim).mean()

        total_loss = (
            self.config.lambda_global * global_loss
            + self.config.lambda_local * local_loss
            + diversity_loss
        )
        # total_loss = global_loss
        # total_loss = local_loss
        return {
            "loss": total_loss,
            "global_loss": global_loss,
            "local_loss": local_loss,
            "focal_loss": focal,
            "dice_loss": dice,
            "diversity_loss": diversity_loss,
        }

    def train_one_epoch(self, epoch: int):
        self.model.train()

        running = {
            "loss": 0.0,
            "global_loss": 0.0,
            "local_loss": 0.0,
            "focal_loss": 0.0,
            "dice_loss": 0.0,
            "diversity_loss": 0.0,
        }

        train_loader = self.build_train_dataloader(epoch)

        for batch in tqdm(train_loader):
            self.optimizer.zero_grad(set_to_none=True)
            loss_dict = self._compute_loss(batch)
            loss_dict["loss"].backward()
            self.optimizer.step()

            running["loss"] += float(loss_dict["loss"].detach().item())
            running["global_loss"] += float(loss_dict["global_loss"].detach().item())
            running["local_loss"] += float(loss_dict["local_loss"].detach().item())
            running["focal_loss"] += float(loss_dict["focal_loss"].detach().item())
            running["dice_loss"] += float(loss_dict["dice_loss"].detach().item())
            running["diversity_loss"] += float(
                loss_dict["diversity_loss"].detach().item()
            )
        num_steps = len(train_loader)
        for k in running:
            running[k] /= num_steps

        print(
            f"[epoch {epoch}] "
            f"loss={running['loss']:.6f} "
            f"global={running['global_loss']:.6f} "
            f"local={running['local_loss']:.6f} "
            f"focal={running['focal_loss']:.6f} "
            f"dice={running['dice_loss']:.6f} "
            f"diversity={running['diversity_loss']:.6f}"
        )
        append_metrics_jsonl(
            self.config.save_dir,
            {
                "time": datetime.now().isoformat(timespec="seconds"),
                "epoch": epoch,
                **running,
            },
        )
        return running

    def evaluate_one_epoch(self, epoch: int):
        self.model.eval()

        detector = ExpertDetector(expert=self.model, device=self.device)
        _, avg = anomaly_detection(
            path=Path(self.config.save_dir) / "eval",
            detector=detector,
            dataset=self.eval_dataset,
            categories=self.eval_categories,
            batch_size=self.config.eval_batch_size,
            namer=lambda d, ds, b: f"{evaluate_namer(d, ds, b)}_e{epoch:03d}",
        )

        print(
            f"[epoch {epoch}] eval "
            f"AUROC={avg.auroc:.6f} AP={avg.ap:.6f} "
            f"P-AUROC={avg.pixel_auroc:.6f} AUPRO={avg.pixel_aupro:.6f}"
        )
        append_metrics_jsonl(
            self.config.save_dir,
            {
                "time": datetime.now().isoformat(timespec="seconds"),
                "epoch": epoch,
                "eval_auroc": avg.auroc,
                "eval_ap": avg.ap,
                "eval_p_auroc": avg.pixel_auroc,
                "eval_aupro": avg.pixel_aupro,
            },
        )
        return avg

    def save_checkpoint(self, epoch: int, metrics: dict[str, float]):
        ckpt = {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "metrics": metrics,
            "config": self.config.__dict__,
        }
        save_path = Path(self.config.save_dir) / f"epoch_{epoch:03d}.pt"
        torch.save(ckpt, save_path)

    def start(self):
        for epoch in range(1, self.config.epochs + 1):
            metrics = self.train_one_epoch(epoch)
            self.evaluate_one_epoch(epoch)
            if epoch % self.config.save_every == 0:
                self.save_checkpoint(epoch, metrics)


def build_eval_dataset(
    dataset: DetectionDataset, image_size: int, categories: str = ""
) -> tuple[DetectionDataset, list[str]]:
    dataset.set_resize(image_size)
    # selected_categories = parse_categories(categories)
    # dataset.filter_categories(selected_categories)
    dataset.filter_categories(["bottle", "cable"])
    return dataset, dataset.get_categories()


app = typer.Typer(help="Anomaly expert training.", pretty_exceptions_enable=False)


@app.command()
def train(
    model_path: str = "Qwen/Qwen3-VL-4B-Instruct",
    dataset: str = "realiad",
    categories: str = "",
    image_size: int = 512,
    vit_dim: int = 1024,
    num_queries: int = 8,
    qformer_depth: int = 3,
    epochs: int = 5,
    batch_size: int = 4,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    save_dir: str = "./output/anomaly_expert",
    save_every: int = 1,
    lambda_global: float = 1.0,
    lambda_local: float = 2.0,
    evalset: str = "visa",
    eval_bs: int = 4,
    bf16: bool = False,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = TrainerConfig(
        dataset=dataset,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        batch_size=batch_size,
        save_dir=save_dir,
        save_every=save_every,
        lambda_global=lambda_global,
        lambda_local=lambda_local,
        eval_batch_size=eval_bs,
    )

    eval_dataset, eval_categories = build_eval_dataset(
        dataset=get_dataset_by_name(evalset),
        image_size=image_size,
        categories=categories,
    )

    model = DecoupledAnomalyExpert(
        patch_extractor=QwenVisualPatchExtractor(
            model_path=model_path,
            device=device,
            bf16=bf16,
        ),
        vit_dim=vit_dim,
        num_queries=num_queries,
        qformer_depth=qformer_depth,
        # output_layers=[5, 11, 17, 23],
        output_layers=[11],
    )

    optimizer = torch.optim.AdamW(
        list([p for p in model.parameters() if p.requires_grad]),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    trainer = AnomalyExpertTrainer(
        model=model,
        optimizer=optimizer,
        eval_dataset=eval_dataset,
        eval_categories=eval_categories,
        device=device,
        config=config,
    )
    trainer.start()


if __name__ == "__main__":
    app()

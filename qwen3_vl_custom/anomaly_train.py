from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import typer
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader

from data.cached_impl import MVTecAD
from data.detection_dataset import TensorSample, TensorSampleBatch
from qwen3_vl_custom.anomaly_expert import DecoupledAnomalyExpert
from qwen3_vl_custom.loss import binary_dice_loss, focal_loss


class SimplePatchExtractor(nn.Module):
	def __init__(self, patch_size: int = 14, in_channels: int = 3, vit_dim: int = 1024):
		super().__init__()
		self.patch_size = patch_size
		self.proj = nn.Linear(in_channels * patch_size * patch_size, vit_dim)

	def forward(self, images: torch.Tensor):
		bsz, _, height, width = images.shape
		patches = torch.nn.functional.unfold(images, kernel_size=self.patch_size, stride=self.patch_size)
		patches = patches.transpose(1, 2)
		patch_tokens = self.proj(patches)

		patch_h = height // self.patch_size
		patch_w = width // self.patch_size
		patch_hw = torch.tensor([[patch_h, patch_w]] * bsz, device=images.device)
		return patch_tokens, patch_hw


def patch_logits_to_map(local_logits: torch.Tensor, patch_hw: torch.Tensor) -> torch.Tensor:
	batch_size = local_logits.size(0)
	patch_maps = []
	for i in range(batch_size):
		h, w = int(patch_hw[i, 0].item()), int(patch_hw[i, 1].item())
		patch_maps.append(local_logits[i : i + 1].view(1, 1, h, w))
	return torch.cat(patch_maps, dim=0)


def project_patch_map_to_mask(local_patch_map: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
	target_h, target_w = masks.shape[-2], masks.shape[-1]
	return F.interpolate(local_patch_map, size=(target_h, target_w), mode="bilinear", align_corners=False)


def parse_categories(categories: str) -> list[str] | None:
	cats = [x.strip() for x in categories.split(",") if x.strip()]
	if not cats:
		return None
	return cats


@dataclass
class TrainerConfig:
	epochs: int = 5
	lr: float = 1e-4
	weight_decay: float = 1e-4
	batch_size: int = 4
	num_workers: int = 4
	save_dir: str = "./output/anomaly_expert_ckpt"
	save_every: int = 1
	lambda_global: float = 1.0
	lambda_local: float = 2.0
	focal_alpha: float = 0.25
	focal_gamma: float = 2.0


class AnomalyExpertTrainer:
	def __init__(
		self,
		model: DecoupledAnomalyExpert,
		patch_extractor: nn.Module,
		optimizer: torch.optim.Optimizer,
		train_loader: DataLoader,
		device: torch.device,
		config: TrainerConfig,
	):
		self.model = model
		self.patch_extractor = patch_extractor
		self.optimizer = optimizer
		self.train_loader = train_loader
		self.device = device
		self.config = config
		Path(config.save_dir).mkdir(parents=True, exist_ok=True)

	def _compute_loss(self, batch: TensorSampleBatch):
		images = batch.images.to(self.device)
		labels = batch.labels.to(self.device).float()
		masks = batch.masks.to(self.device)

		patch_tokens, patch_hw = self.patch_extractor(images)
		outputs = self.model(patch_tokens)

		global_loss = F.binary_cross_entropy_with_logits(outputs["global_logit"], labels)

		local_patch_map = patch_logits_to_map(outputs["local_logits"], patch_hw)
		local_mask_map_logits = project_patch_map_to_mask(local_patch_map, masks).squeeze(1)
		local_mask_map_prob = torch.sigmoid(local_mask_map_logits)

		local_targets = masks.bool()
		local_binary_probs = torch.stack([1.0 - local_mask_map_prob, local_mask_map_prob], dim=-1).view(-1, 2)
		local_targets_flat = local_targets.view(-1)

		focal = focal_loss(
			local_binary_probs,
			local_targets_flat,
			alpha=self.config.focal_alpha,
			gamma=int(self.config.focal_gamma),
		)
		dice = binary_dice_loss(local_mask_map_prob, local_targets)
		local_loss = focal + dice

		total_loss = self.config.lambda_global * global_loss + self.config.lambda_local * local_loss
		return {
			"loss": total_loss,
			"global_loss": global_loss,
			"local_loss": local_loss,
			"focal_loss": focal,
			"dice_loss": dice,
		}

	def train_one_epoch(self, epoch: int):
		self.model.train()
		self.patch_extractor.train()

		running = {
			"loss": 0.0,
			"global_loss": 0.0,
			"local_loss": 0.0,
			"focal_loss": 0.0,
			"dice_loss": 0.0,
		}

		for batch in self.train_loader:
			self.optimizer.zero_grad(set_to_none=True)
			loss_dict = self._compute_loss(batch)
			loss_dict["loss"].backward()
			self.optimizer.step()

			running["loss"] += float(loss_dict["loss"].detach().item())
			running["global_loss"] += float(loss_dict["global_loss"].detach().item())
			running["local_loss"] += float(loss_dict["local_loss"].detach().item())
			running["focal_loss"] += float(loss_dict["focal_loss"].detach().item())
			running["dice_loss"] += float(loss_dict["dice_loss"].detach().item())

		num_steps = len(self.train_loader)
		for k in running:
			running[k] /= num_steps

		print(
			f"[epoch {epoch}] "
			f"loss={running['loss']:.6f} "
			f"global={running['global_loss']:.6f} "
			f"local={running['local_loss']:.6f} "
			f"focal={running['focal_loss']:.6f} "
			f"dice={running['dice_loss']:.6f}"
		)
		return running

	def save_checkpoint(self, epoch: int, metrics: dict[str, float]):
		ckpt = {
			"epoch": epoch,
			"model": self.model.state_dict(),
			"patch_extractor": self.patch_extractor.state_dict(),
			"optimizer": self.optimizer.state_dict(),
			"metrics": metrics,
			"config": self.config.__dict__,
		}
		save_path = Path(self.config.save_dir) / f"epoch_{epoch:03d}.pt"
		torch.save(ckpt, save_path)

	def fit(self):
		for epoch in range(1, self.config.epochs + 1):
			metrics = self.train_one_epoch(epoch)
			if epoch % self.config.save_every == 0:
				self.save_checkpoint(epoch, metrics)


def build_mvtec_dataloader(
	batch_size: int,
	num_workers: int,
	image_size: int,
	categories: str,
):
	dataset = MVTecAD()
	dataset.set_resize(image_size)
	dataset.filter_categories(parse_categories(categories))

	category_datasets = [dataset[category] for category in dataset.get_categories()]
	train_dataset = ConcatDataset(category_datasets)
	return DataLoader(
		train_dataset,
		batch_size=batch_size,
		shuffle=True,
		num_workers=num_workers,
		pin_memory=True,
		collate_fn=TensorSample.collate_fn,
	)


app = typer.Typer(help="Anomaly expert training.", pretty_exceptions_enable=False)


@app.command()
def main(
	categories: str = "",
	image_size: int = 448,
	vit_dim: int = 1024,
	llm_dim: int = 2560,
	num_queries: int = 8,
	qformer_depth: int = 3,
	patch_size: int = 14,
	epochs: int = 5,
	batch_size: int = 4,
	num_workers: int = 4,
	lr: float = 1e-4,
	weight_decay: float = 1e-4,
	save_dir: str = "./output/anomaly_expert_ckpt",
	save_every: int = 1,
	lambda_global: float = 1.0,
	lambda_local: float = 2.0,
	focal_alpha: float = 0.25,
	focal_gamma: float = 2.0,
):
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	cfg = TrainerConfig(
		epochs=epochs,
		lr=lr,
		weight_decay=weight_decay,
		batch_size=batch_size,
		num_workers=num_workers,
		save_dir=save_dir,
		save_every=save_every,
		lambda_global=lambda_global,
		lambda_local=lambda_local,
		focal_alpha=focal_alpha,
		focal_gamma=focal_gamma,
	)

	train_loader = build_mvtec_dataloader(
		batch_size=batch_size,
		num_workers=num_workers,
		image_size=image_size,
		categories=categories,
	)

	model = DecoupledAnomalyExpert(
		vit_dim=vit_dim,
		llm_dim=llm_dim,
		num_queries=num_queries,
		qformer_depth=qformer_depth,
	).to(device)
	patch_extractor = SimplePatchExtractor(
		patch_size=patch_size,
		in_channels=3,
		vit_dim=vit_dim,
	).to(device)

	optimizer = torch.optim.AdamW(
		list(model.parameters()) + list(patch_extractor.parameters()),
		lr=cfg.lr,
		weight_decay=cfg.weight_decay,
	)

	trainer = AnomalyExpertTrainer(
		model=model,
		patch_extractor=patch_extractor,
		optimizer=optimizer,
		train_loader=train_loader,
		device=device,
		config=cfg,
	)
	trainer.fit()


if __name__ == "__main__":
	app()

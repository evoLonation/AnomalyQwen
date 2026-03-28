import json
import sys
import types
from pathlib import Path
from typing import Any

import torch
from torch import nn


class QFormerLayer(nn.Module):
    def __init__(self, dim: int, dropout: float, num_heads: int = 8, mlp_ratio: float = 4.0):
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.cross_norm = nn.LayerNorm(dim)
        self.ffn_norm = nn.LayerNorm(dim)

        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        hidden_dim = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, queries: torch.Tensor, patch_tokens: torch.Tensor) -> torch.Tensor:
        q_self = self.self_norm(queries)
        self_out, _ = self.self_attn(q_self, q_self, q_self)
        queries = queries + self_out

        q_cross = self.cross_norm(queries)
        cross_out, _ = self.cross_attn(q_cross, patch_tokens, patch_tokens)
        queries = queries + cross_out

        queries = queries + self.ffn(self.ffn_norm(queries))
        return queries


class QFormerEncoder(nn.Module):
    def __init__(self, dim: int, num_queries: int, depth: int, dropout: float):
        super().__init__()
        self.query_tokens = nn.Parameter(torch.randn(1, num_queries, dim) * 0.02)
        self.layers = nn.ModuleList([QFormerLayer(dim=dim, dropout=dropout) for _ in range(depth)])

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        batch_size = patch_tokens.size(0)
        queries = self.query_tokens.expand(batch_size, -1, -1)
        for layer in self.layers:
            queries = layer(queries, patch_tokens)
        return queries


class AnomalyTokenMLP(nn.Module):
    def __init__(self, vit_dim: int, llm_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vit_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.net(tokens)


def _read_total_state(task_dir: Path) -> dict[str, Any]:
    total_state_file = task_dir / "total_state.json"
    if not total_state_file.exists():
        raise FileNotFoundError(f"total_state.json not found under: {task_dir}")
    return json.loads(total_state_file.read_text(encoding="utf-8"))


def _resolve_anomaly_evaluator_root(task_dir: Path) -> Path:
    for parent in [task_dir, *task_dir.parents]:
        if (parent / "train" / "checkpoint.py").exists() and (parent / "qwen3_vl" / "model.py").exists():
            return parent
    raise FileNotFoundError(f"cannot locate AnomalyEvaluator root from task_dir: {task_dir}")


def _resolve_epoch(total_state: dict[str, Any], epoch: int) -> int:
    if epoch >= 0:
        return epoch
    trained_epoch = int(total_state.get("trained_epoch", -1))
    if trained_epoch < 0:
        raise ValueError("total_state has no valid trained_epoch")
    return trained_epoch


def _install_legacy_checkpoint_shims():
    # Shim legacy pickled classes to avoid importing AnomalyEvaluator source files
    # that may use newer Python syntax.
    common_pkg = sys.modules.get("common")
    if common_pkg is None:
        common_pkg = types.ModuleType("common")
        sys.modules["common"] = common_pkg

    repro_mod = sys.modules.get("common.repro")
    if repro_mod is None:
        repro_mod = types.ModuleType("common.repro")

        class GlobalRNGStates:
            pass

        repro_mod.GlobalRNGStates = GlobalRNGStates
        sys.modules["common.repro"] = repro_mod
        setattr(common_pkg, "repro", repro_mod)

    reproducibility_mod = sys.modules.get("common.reproducibility")
    if reproducibility_mod is None:
        reproducibility_mod = types.ModuleType("common.reproducibility")
        reproducibility_mod.GlobalRNGStates = getattr(repro_mod, "GlobalRNGStates")
        sys.modules["common.reproducibility"] = reproducibility_mod
        setattr(common_pkg, "reproducibility", reproducibility_mod)

    train_pkg = sys.modules.get("train")
    if train_pkg is None:
        train_pkg = types.ModuleType("train")
        sys.modules["train"] = train_pkg

    checkpoint_mod = sys.modules.get("train.checkpoint")
    if checkpoint_mod is None:
        checkpoint_mod = types.ModuleType("train.checkpoint")

        class TrainCheckpointState:
            pass

        checkpoint_mod.TrainCheckpointState = TrainCheckpointState
        sys.modules["train.checkpoint"] = checkpoint_mod
        setattr(train_pkg, "checkpoint", checkpoint_mod)


def _load_ckpt_object(ckpt_file: Path, task_dir: Path):
    try:
        return torch.load(ckpt_file.as_posix(), map_location="cpu", weights_only=False)
    except (ModuleNotFoundError, SyntaxError):
        _install_legacy_checkpoint_shims()
        evaluator_root = _resolve_anomaly_evaluator_root(task_dir)
        if evaluator_root.as_posix() not in sys.path:
            sys.path.insert(0, evaluator_root.as_posix())
        return torch.load(ckpt_file.as_posix(), map_location="cpu", weights_only=False)


def _extract_state_dict(ckpt_obj) -> dict[str, torch.Tensor]:
    if isinstance(ckpt_obj, dict):
        if "model" in ckpt_obj and isinstance(ckpt_obj["model"], dict):
            return ckpt_obj["model"]
        return ckpt_obj
    if hasattr(ckpt_obj, "model") and isinstance(ckpt_obj.model, dict):
        return ckpt_obj.model
    raise ValueError("checkpoint object does not contain model state dict")


def _split_qformer_state_dicts(state_dict: dict[str, torch.Tensor]) -> dict[int, dict[str, torch.Tensor]]:
    qformer_states: dict[int, dict[str, torch.Tensor]] = {}
    for key, value in state_dict.items():
        if not key.startswith("expert_list."):
            continue
        parts = key.split(".")
        if len(parts) < 4:
            continue
        if parts[2] != "qformer":
            continue
        layer_idx = int(parts[1])
        inner_key = ".".join(parts[3:])
        if layer_idx not in qformer_states:
            qformer_states[layer_idx] = {}
        qformer_states[layer_idx][inner_key] = value
    return qformer_states


def load_expert_layer_map(task_dir: str, epoch: int = -1) -> dict[int, QFormerEncoder]:
    task_path = Path(task_dir)
    total_state = _read_total_state(task_path)
    train_config = total_state.get("config", {})

    output_layers = [int(x) for x in train_config.get("output_layers", [])]
    qformer_depth = int(train_config.get("qformer_depth", 3))
    dropout = float(train_config.get("dropout", 0.0))
    configured_num_queries = int(train_config.get("num_queries", 8))

    if not output_layers:
        raise ValueError("output_layers is empty in total_state config")

    resolved_epoch = _resolve_epoch(total_state, epoch)
    ckpt_file = task_path / "ckpt" / f"ckpt_epoch_{resolved_epoch}.pt"
    if not ckpt_file.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_file}")

    state_dict = _extract_state_dict(_load_ckpt_object(ckpt_file, task_path))
    expert_index_state_map = _split_qformer_state_dicts(state_dict)

    layer_map: dict[int, QFormerEncoder] = {}
    for expert_index, layer_id in enumerate(output_layers):
        if expert_index not in expert_index_state_map:
            raise ValueError(f"missing expert_list.{expert_index} in checkpoint state")

        qformer_state = expert_index_state_map[expert_index]
        query_key = "query_tokens"
        if query_key not in qformer_state:
            raise ValueError(f"missing qformer.{query_key} for expert_list.{expert_index}")

        query_shape = qformer_state[query_key].shape
        num_queries = int(query_shape[1]) if len(query_shape) >= 2 else configured_num_queries
        vit_dim = int(query_shape[-1])

        qformer = QFormerEncoder(
            dim=vit_dim,
            num_queries=num_queries,
            depth=qformer_depth,
            dropout=dropout,
        )

        load_result = qformer.load_state_dict(qformer_state, strict=True)
        if load_result.missing_keys or load_result.unexpected_keys:
            raise ValueError(
                "failed strict loading for qformer"
                f" layer_id={layer_id}, missing={load_result.missing_keys}, unexpected={load_result.unexpected_keys}"
            )

        qformer.eval()
        layer_map[int(layer_id)] = qformer

    return layer_map

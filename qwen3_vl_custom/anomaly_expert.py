import torch
import torch.nn.functional as F
from torch import nn


class QFormerLayer(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.0):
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
        # Reuse normalized tensors to avoid repeated LayerNorm compute.
        q_self = self.self_norm(queries)
        self_out, _ = self.self_attn(q_self, q_self, q_self)
        queries = queries + self_out

        q_cross = self.cross_norm(queries)
        cross_out, _ = self.cross_attn(q_cross, patch_tokens, patch_tokens)
        queries = queries + cross_out

        queries = queries + self.ffn(self.ffn_norm(queries))
        return queries


class QFormerEncoder(nn.Module):
    def __init__(self, dim: int, num_queries: int = 8, depth: int = 3, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.num_queries = num_queries
        self.query_tokens = nn.Parameter(torch.randn(1, num_queries, dim) * 0.02)
        self.layers = nn.ModuleList(
            [QFormerLayer(dim=dim, num_heads=num_heads, mlp_ratio=4.0, dropout=dropout) for _ in range(depth)]
        )

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        batch_size = patch_tokens.size(0)
        queries = self.query_tokens.expand(batch_size, -1, -1)
        for layer in self.layers:
            queries = layer(queries, patch_tokens)
        return queries

class AnomalyTokenMLP(nn.Module):
    def __init__(self, vit_dim: int, llm_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(vit_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )

    def forward(self, anomaly_tokens: torch.Tensor) -> torch.Tensor:
        # anomaly_tokens: [B, num_anomaly_tokens, vit_dim]
        return self.mlp(anomaly_tokens)

class DecoupledAnomalyExpert(nn.Module):
    def __init__(
        self,
        vit_dim: int,
        llm_dim: int,
        num_queries: int = 8,
        qformer_depth: int = 3,
        qformer_heads: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.vit_dim = vit_dim
        self.llm_dim = llm_dim

        self.qformer = QFormerEncoder(
            dim=vit_dim,
            num_queries=num_queries,
            depth=qformer_depth,
            num_heads=qformer_heads,
            dropout=dropout,
        )

        # global branch: per-query logit -> max over queries -> BCE
        self.global_head = nn.Sequential(
            nn.Linear(vit_dim, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )

        # local branch: project query, compute similarity with patch tokens
        self.local_query_proj = nn.Linear(vit_dim, vit_dim)

        # stage-2 branch: map 8 anomaly tokens into text embedding space
        self.token_to_text = AnomalyTokenMLP(vit_dim, llm_dim)

    def forward(self, patch_tokens: torch.Tensor):
        # patch_tokens: [B, N, D], N is pre-merge patch length
        query_tokens = self.qformer(patch_tokens)

        global_logits_per_query = self.global_head(query_tokens).squeeze(-1)
        global_logit = global_logits_per_query.max(dim=1).values

        query_for_local = F.normalize(self.local_query_proj(query_tokens), dim=-1)
        patch_for_local = F.normalize(patch_tokens, dim=-1)
        local_similarity = torch.matmul(query_for_local, patch_for_local.transpose(1, 2))
        local_logits = local_similarity.max(dim=1).values

        return {
            "query_tokens": query_tokens,
            "global_logits_per_query": global_logits_per_query,
            "global_logit": global_logit,
            "local_similarity": local_similarity,
            "local_logits": local_logits,
        }

    def encode_anomaly_text_tokens(self, patch_tokens: torch.Tensor, detach_qformer: bool = True) -> torch.Tensor:
        if detach_qformer:
            with torch.no_grad():
                query_tokens = self.qformer(patch_tokens)
        else:
            query_tokens = self.qformer(patch_tokens)
        return self.token_to_text(query_tokens)
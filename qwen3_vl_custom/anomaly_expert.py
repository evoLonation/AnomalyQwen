import torch
import torch.nn.functional as F
from torch import nn

from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor


class QFormerLayer(nn.Module):
    def __init__(
        self, dim: int, num_heads: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.0
    ):
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.cross_norm = nn.LayerNorm(dim)
        self.ffn_norm = nn.LayerNorm(dim)

        self.self_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )

        hidden_dim = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )

    def forward(
        self, queries: torch.Tensor, patch_tokens: torch.Tensor
    ) -> torch.Tensor:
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
    def __init__(
        self,
        dim: int,
        num_queries: int = 8,
        depth: int = 3,
        num_heads: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.query_tokens = nn.Parameter(torch.randn(1, num_queries, dim) * 0.02)
        self.layers = nn.ModuleList(
            [
                QFormerLayer(
                    dim=dim, num_heads=num_heads, mlp_ratio=4.0, dropout=dropout
                )
                for _ in range(depth)
            ]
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


class QwenVisualPatchExtractor(nn.Module):
    def __init__(self, model_path: str, device: torch.device, bf16: bool = False):
        super().__init__()
        dtype = torch.bfloat16 if bf16 else torch.float16
        full_model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=dtype,
            attn_implementation="flash_attention_2",
        )
        nn.Module.to(full_model, device=device)
        self.visual = full_model.model.visual
        self.post_norm = nn.LayerNorm(
            full_model.config.vision_config.hidden_size, dtype=dtype
        )
        del full_model

        processor = Qwen3VLProcessor.from_pretrained(model_path)
        self.image_processor = getattr(processor, "image_processor")
        self.device = device
        self.to(device)

        self.visual.eval()
        for p in self.visual.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def _extract_pre_merge_tokens(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        output_layers: list[int] | None = None,
    ) -> list[torch.Tensor]:
        if output_layers is None:
            output_layers = [len(self.visual.blocks) - 1]
        hidden_states = self.visual.patch_embed(pixel_values)
        pos_embeds = self.visual.fast_pos_embed_interpolate(image_grid_thw)
        hidden_states = hidden_states + pos_embeds

        rotary_pos_emb = self.visual.rot_pos_emb(image_grid_thw)
        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        cu_seqlens = torch.repeat_interleave(
            image_grid_thw[:, 1] * image_grid_thw[:, 2], image_grid_thw[:, 0]
        ).cumsum(
            dim=0,
            dtype=torch.int32,
        )
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

        outputs = []
        for layer_i, blk in enumerate(self.visual.blocks):
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
            )
            if layer_i in output_layers:
                outputs.append(self.post_norm(hidden_states))
        return outputs

    @torch.no_grad()
    def forward(self, images: torch.Tensor, output_layers: list[int] | None = None):
        image_list = [img.detach().cpu() for img in images]
        image_inputs = self.image_processor(images=image_list, return_tensors="pt", do_rescale=False)

        pixel_values = image_inputs["pixel_values"].to(
            self.device, dtype=self.visual.dtype
        )
        image_grid_thw = image_inputs["image_grid_thw"].to(self.device)

        pre_merge_tokens_list = self._extract_pre_merge_tokens(
            pixel_values, image_grid_thw, output_layers
        )
        split_sizes = image_grid_thw.prod(-1).tolist()
        patch_tokens_list = []
        for pre_merge_tokens in pre_merge_tokens_list:
            token_list = torch.split(pre_merge_tokens, split_sizes)

            if len({tokens.shape[0] for tokens in token_list}) != 1:
                raise ValueError(
                    "Batch has variable token lengths. Please keep a fixed image_size during training."
                )

            patch_tokens = torch.stack(token_list, dim=0)
            patch_tokens_list.append(patch_tokens)
        assert (
            image_grid_thw[0, 0] == 1
        ), "Batch size > 1 with multiple images per sample is not supported."
        patch_hw = image_grid_thw[:, 1:3].to(device=patch_tokens_list[-1].device)
        assert (
            len({(hw[0].item(), hw[1].item()) for hw in patch_hw}) == 1
        ), "All images must have the same patch grid size."
        return patch_tokens_list, (patch_hw[0][0].item(), patch_hw[0][1].item())


class AnomalyExpertLayer(nn.Module):
    def __init__(
        self,
        vit_dim: int,
        num_queries: int = 8,
        qformer_depth: int = 3,
        qformer_heads: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.qformer = QFormerEncoder(
            dim=vit_dim,
            num_queries=num_queries,
            depth=qformer_depth,
            num_heads=qformer_heads,
            dropout=dropout,
        )

        # global branch: per-query logit -> max over queries -> BCE
        self.global_head = nn.Sequential(
            nn.Linear(vit_dim, vit_dim // 2),
            nn.GELU(),
            nn.Linear(vit_dim // 2, 1),
        )

        # local branch: project query, compute similarity with patch tokens
        # self.local_query_proj = nn.Linear(vit_dim, vit_dim)
        # self.local_patch_proj = nn.Linear(vit_dim, vit_dim)
        # self.temperature = nn.Parameter(torch.ones([]) * 0.07)
        self.local_decoder = nn.Sequential(
            nn.Linear(vit_dim * 2, vit_dim // 2),
            nn.LayerNorm(vit_dim // 2),
            nn.GELU(),
            nn.Linear(vit_dim // 2, 1),
        )

        # self.local_concat_proj = nn.Linear(vit_dim * 2, 1)

    def forward(self, patch_tokens: torch.Tensor):
        # patch_tokens: [B, N, D], N is pre-merge patch length
        query_tokens = self.qformer(patch_tokens)

        # global_logits_per_query = self.global_head(query_tokens).squeeze(-1)
        # global_logit = global_logits_per_query.max(dim=1).values

        # query_for_local = F.normalize(
        #     self.local_query_proj(query_tokens), dim=-1
        # )  # [B, num_queries, D]
        # patch_for_local = F.normalize(
        #     self.local_patch_proj(patch_tokens), dim=-1
        # )  # [B, N, D]
        # local_similarity = torch.matmul(
        #     query_for_local, patch_for_local.transpose(1, 2)
        # )  # [B, num_queries, N]
        # print(local_logits.min().item(), local_logits.max().item())
        # print(local_similarity.min().item(), local_similarity.max().item())
        # local_logits = local_similarity / torch.clamp(self.temperature, min=1e-4)
        # local_logits = local_logits.max(dim=1).values  # [B, N]
        # local_logits = local_logits.logsumexp(dim=1)
        # local_scores = torch.sigmoid(local_logits)

        concat_query_patch = torch.cat(
            [
                patch_tokens[:, None, :, :].expand(-1, query_tokens.shape[1], -1, -1),
                query_tokens[:, :, None, :].expand(-1, -1, patch_tokens.shape[1], -1),
            ],
            dim=-1,
        )  # [B, num_queries, N, 2*D]
        local_logits = self.local_decoder(concat_query_patch).squeeze(-1)  # [B, num_queries, N]
        # local_logits = local_logits.logsumexp(dim=1)  # [B, N]
        local_scores = torch.sigmoid(local_logits)  # [B, num_queries, N]
        local_scores = local_scores.mean(dim=1)  # [B, N]

        # local_scores = (local_similarity + 1) / 2  # scale cosine similarity to [0, 1]
        # local_scores = local_scores.max(dim=1).values  # [B, N]

        # global_logit = local_logits.max(dim=1).values  # [B]

        # concat_query_patch = torch.cat(
        #     [patch_tokens[:, :, None, :], query_tokens[:, None, :, :]],
        #     dim=-1,
        # )
        # local_logits = self.local_concat_proj(concat_query_patch).squeeze(-1)
        # local_logits = local_logits.max(dim=-1).values  # [B, N]
        # local_scores = torch.sigmoid(local_logits)
        # global_score = local_scores.max(dim=1).values  # [B]
        # global_score = local_scores.topk(k=5, dim=1).values.mean(dim=1)  # [B]
        
        global_logits = self.global_head(query_tokens).squeeze(-1)  # [B, num_queries]
        global_scores = torch.sigmoid(global_logits)  # [B, num_queries]
        global_score = global_scores.mean(dim=1)  # [B]
        # global_logits = global_logits.logsumexp(dim=1)  # [B]
        # global_logits = global_logits.mean(dim=1)  # [B]
        # global_score = torch.sigmoid(global_logits)
        return global_score, local_scores, query_tokens


class DecoupledAnomalyExpert(nn.Module):
    def __init__(
        self,
        patch_extractor: QwenVisualPatchExtractor,
        vit_dim: int,
        output_layers: list[int] = [5, 11, 17, 23],
        num_queries: int = 8,
        qformer_depth: int = 3,
        qformer_heads: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.vit_dim = vit_dim
        self.output_layers = output_layers

        self.expert_list = nn.ModuleList(
            [
                AnomalyExpertLayer(
                    vit_dim=vit_dim,
                    num_queries=num_queries,
                    qformer_depth=qformer_depth,
                    qformer_heads=qformer_heads,
                    dropout=dropout,
                )
                for _ in range(len(output_layers))
            ]
        )

        # 用列表包起来防止被nn.Module认为是子模块，从而不参与训练
        patch_extractor.eval()
        for p in patch_extractor.parameters():
            p.requires_grad = False
        self.patch_extractor = [patch_extractor]

    def forward(self, pixel_values: torch.Tensor):
        # pixel_values: [B, C, H, W], already normalized to [0, 1]
        patch_tokens_list, patch_hw = self.patch_extractor[0](
            pixel_values, output_layers=self.output_layers
        )
        global_scores_list = []
        local_pixel_map_scores_list = []
        query_for_local_list = []
        for expert, patch_tokens in zip(self.expert_list, patch_tokens_list):
            patch_tokens = patch_tokens.to(dtype=next(expert.parameters()).dtype)
            global_score, local_scores, query_for_local = expert(patch_tokens)
            local_patch_map_scores = local_scores.reshape(-1, patch_hw[0], patch_hw[1])
            local_pixel_map_scores = F.interpolate(
                local_patch_map_scores.unsqueeze(1),
                size=pixel_values.shape[2:],
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)
            global_scores_list.append(global_score)
            local_pixel_map_scores_list.append(local_pixel_map_scores)
            query_for_local_list.append(query_for_local)
        global_score = torch.stack(global_scores_list, dim=0).mean(dim=0)
        local_pixel_map_scores = torch.stack(local_pixel_map_scores_list, dim=0).mean(
            dim=0
        )
        query_for_local = torch.stack(query_for_local_list, dim=0)
        return global_score, local_pixel_map_scores, query_for_local

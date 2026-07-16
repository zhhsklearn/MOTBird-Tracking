import torch
import torch.nn as nn
import torch.nn.functional as F


class AppearanceReIDHead(nn.Module):
    """Explicit appearance embedding head for bird track association."""

    def __init__(
            self,
            input_dim: int,
            embedding_dim: int,
            hidden_dim: int,
            dropout: float,
            num_id_vocabulary: int,
            use_temporal: bool = False,
            temporal_k: int = 5,
            temporal_hidden_dim: int = 256,
            temporal_dropout: float = 0.1,
            temporal_blend: float = 0.5,
            temporal_aggregation: str = "gru_attention",
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_id_vocabulary = num_id_vocabulary
        self.use_temporal = use_temporal
        self.temporal_k = max(1, int(temporal_k))
        self.temporal_blend = float(temporal_blend)
        self.temporal_aggregation = str(temporal_aggregation).lower()
        if self.temporal_aggregation in {"gru", "attention"}:
            self.temporal_aggregation = "gru_attention"
        if self.temporal_aggregation not in {"gru_attention", "mean", "ema"}:
            raise ValueError(f"Unsupported temporal aggregation: {temporal_aggregation}")

        self.projector = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )
        if self.use_temporal:
            temporal_hidden_dim = max(2, int(temporal_hidden_dim))
            if temporal_hidden_dim % 2 == 1:
                temporal_hidden_dim += 1
            self.temporal_input = nn.Sequential(
                nn.LayerNorm(embedding_dim),
                nn.Linear(embedding_dim, temporal_hidden_dim),
                nn.GELU(),
                nn.Dropout(temporal_dropout),
            )
            self.temporal_encoder = nn.GRU(
                input_size=temporal_hidden_dim,
                hidden_size=temporal_hidden_dim // 2,
                batch_first=True,
                bidirectional=True,
            )
            self.temporal_attention = nn.Sequential(
                nn.LayerNorm(temporal_hidden_dim),
                nn.Linear(temporal_hidden_dim, 1),
            )
            self.temporal_output = nn.Linear(temporal_hidden_dim, embedding_dim)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward_features(self, features: torch.Tensor) -> torch.Tensor:
        embeddings = F.normalize(self.projector(features), p=2, dim=-1)
        return embeddings

    def aggregate_embedding_sequence(
            self,
            embeddings: torch.Tensor,
            masks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Aggregate K recent embeddings into one normalized temporal descriptor."""
        if embeddings.ndim == 2:
            embeddings = embeddings.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
        if embeddings.shape[1] == 0:
            output = torch.zeros(
                embeddings.shape[0],
                embeddings.shape[-1],
                dtype=embeddings.dtype,
                device=embeddings.device,
            )
            return output[0] if squeeze_output else output
        embeddings = embeddings[:, -self.temporal_k:]
        if masks is None:
            valid = torch.ones(
                embeddings.shape[:2],
                dtype=torch.bool,
                device=embeddings.device,
            )
        else:
            valid = (~masks[:, -self.temporal_k:]).to(torch.bool)

        if not self.use_temporal or self.temporal_aggregation == "mean":
            weights = valid.to(embeddings.dtype).unsqueeze(-1)
            pooled = (embeddings * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
            pooled = F.normalize(pooled, p=2, dim=-1)
            return pooled[0] if squeeze_output else pooled

        empty = ~valid.any(dim=1)
        if empty.any():
            valid = valid.clone()
            valid[empty, -1] = True
            embeddings = embeddings.clone()
            embeddings[empty, -1] = 0.0

        if self.temporal_aggregation == "ema":
            weights = valid.to(embeddings.dtype)
            steps = torch.arange(
                embeddings.shape[1],
                dtype=embeddings.dtype,
                device=embeddings.device,
            )
            recency = torch.pow(
                torch.full_like(steps, 0.7),
                embeddings.shape[1] - 1 - steps,
            )
            weights = weights * recency.unsqueeze(0)
            pooled = (embeddings * weights.unsqueeze(-1)).sum(dim=1) / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
            pooled = F.normalize(pooled, p=2, dim=-1)
            if empty.any():
                pooled = pooled.clone()
                pooled[empty] = 0.0
            return pooled[0] if squeeze_output else pooled

        tokens = self.temporal_input(embeddings)
        encoded, _ = self.temporal_encoder(tokens)
        attn_logits = self.temporal_attention(encoded).squeeze(-1)
        attn_logits = attn_logits.masked_fill(~valid, torch.finfo(attn_logits.dtype).min)
        attn_weights = torch.softmax(attn_logits, dim=1).unsqueeze(-1)
        pooled = (encoded * attn_weights).sum(dim=1)
        pooled = F.normalize(self.temporal_output(pooled), p=2, dim=-1)
        if empty.any():
            pooled = pooled.clone()
            pooled[empty] = 0.0
        return pooled[0] if squeeze_output else pooled

    def aggregate_history_embeddings(
            self,
            embeddings: torch.Tensor,
            current_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        context = self.aggregate_embedding_sequence(embeddings=embeddings, masks=None)
        if not self.use_temporal:
            return context
        if current_embedding is None:
            current_embedding = embeddings[-1] if embeddings.ndim == 2 else embeddings[:, -1, :]
        blend = min(max(self.temporal_blend, 0.0), 1.0)
        return F.normalize((1.0 - blend) * current_embedding + blend * context, p=2, dim=-1)

    def _temporalize_trajectory_embeddings(
            self,
            embeddings: torch.Tensor,
            masks: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_temporal or embeddings.ndim != 5 or masks is None:
            return embeddings

        batch_size, num_groups, num_frames, num_tracks, embedding_dim = embeddings.shape
        temporal_embeddings = []
        for frame_idx in range(num_frames):
            start_idx = max(0, frame_idx + 1 - self.temporal_k)
            window = embeddings[:, :, start_idx:frame_idx + 1, :, :]
            window_masks = masks[:, :, start_idx:frame_idx + 1, :]
            window = window.permute(0, 1, 3, 2, 4).reshape(-1, window.shape[2], embedding_dim)
            window_masks = window_masks.permute(0, 1, 3, 2).reshape(-1, window_masks.shape[2])
            context = self.aggregate_embedding_sequence(embeddings=window, masks=window_masks)
            context = context.reshape(batch_size, num_groups, num_tracks, embedding_dim)
            temporal_embeddings.append(context)

        temporal_embeddings = torch.stack(temporal_embeddings, dim=2)
        blend = min(max(self.temporal_blend, 0.0), 1.0)
        return F.normalize((1.0 - blend) * embeddings + blend * temporal_embeddings, p=2, dim=-1)

    def forward(self, seq_info: dict) -> dict:
        trajectory_embeddings = self.forward_features(seq_info["trajectory_features"])
        unknown_embeddings = self.forward_features(seq_info["unknown_features"])
        trajectory_embeddings = self._temporalize_trajectory_embeddings(
            embeddings=trajectory_embeddings,
            masks=seq_info.get("trajectory_masks"),
        )
        return {
            "trajectory_embeddings": trajectory_embeddings,
            "unknown_embeddings": unknown_embeddings,
        }

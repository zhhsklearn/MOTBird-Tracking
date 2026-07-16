import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
from torch.utils.checkpoint import checkpoint


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance.
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    Args:
        alpha: Weighting factor per class [num_classes]
        gamma: Focusing parameter (default 2.0)
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer('alpha', torch.tensor(alpha, dtype=torch.float32))
        else:
            self.alpha = None

    def forward(self, logits, targets, mask=None):
        """
        Args:
            logits: [N, num_classes] raw predictions
            targets: [N] ground truth class indices
            mask: [N] bool tensor, True = valid (compute loss), False = ignore
        """
        if mask is not None:
            logits = logits[mask]
            targets = targets[mask]
        
        if logits.shape[0] == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device)[targets]
            focal_loss = alpha_t * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class ActionClassifier(nn.Module):
    """Per-track action classifier with temporal attention."""

    def __init__(self, input_dim: int, num_actions: int, hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        if hidden_dim % 2 != 0:
            hidden_dim += 1
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.box_proj = nn.Linear(8, hidden_dim)
        self.temporal_encoder = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(
            self,
            trajectory_features: torch.Tensor,
            trajectory_masks: torch.Tensor | None = None,
            trajectory_boxes: torch.Tensor | None = None,
    ):
        """
        Args:
            trajectory_features: [B, G, T, N, D] DETR features from trajectory modeling
            trajectory_masks: [B, G, T, N], True means padded/invalid
            trajectory_boxes: [B, G, T, N, 4] normalized cxcywh boxes
        Returns:
            action_logits: [B, N, num_actions] per-track action predictions
        """
        if trajectory_masks is None:
            group_valid = torch.ones(
                trajectory_features.shape[:-1],
                dtype=torch.bool,
                device=trajectory_features.device,
            )
        else:
            group_valid = ~trajectory_masks

        valid = group_valid.to(trajectory_features.dtype)[..., None]
        denom = valid.sum(dim=1).clamp(min=1.0)
        frame_tokens = (trajectory_features * valid).sum(dim=1) / denom
        frame_valid = group_valid.any(dim=1)

        if trajectory_boxes is not None:
            boxes = (trajectory_boxes * valid).sum(dim=1) / denom
            prev_boxes = torch.cat([boxes[:, :1], boxes[:, :-1]], dim=1)
            box_motion = torch.cat([boxes, boxes - prev_boxes], dim=-1)
        else:
            box_motion = None

        bsz, steps, num_tracks, _ = frame_tokens.shape
        track_tokens = einops.rearrange(frame_tokens, "b t n d -> (b n) t d")
        track_valid = einops.rearrange(frame_valid, "b t n -> (b n) t")
        if box_motion is not None:
            track_motion = einops.rearrange(box_motion, "b t n d -> (b n) t d")
        else:
            track_motion = None

        empty_tracks = ~track_valid.any(dim=1)
        if empty_tracks.any():
            track_valid = track_valid.clone()
            track_valid[empty_tracks, 0] = True

        temporal_tokens = self.input_proj(self.input_norm(track_tokens))
        if track_motion is not None:
            temporal_tokens = temporal_tokens + self.box_proj(track_motion.to(temporal_tokens.dtype))
        temporal_tokens, _ = self.temporal_encoder(temporal_tokens)
        attention_logits = self.attention(temporal_tokens).squeeze(-1)
        attention_logits = attention_logits.masked_fill(~track_valid, torch.finfo(attention_logits.dtype).min)
        attention_weights = attention_logits.softmax(dim=1)
        pooled = (temporal_tokens * attention_weights[..., None]).sum(dim=1)
        pooled = einops.rearrange(pooled, "(b n) d -> b n d", b=bsz, n=num_tracks)
        return self.classifier(pooled)


class VideoActionClassifier(nn.Module):
    """Video-level action classification head with temporal modeling."""

    def __init__(self, input_dim: int, num_actions: int, hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        if hidden_dim % 2 != 0:
            hidden_dim += 1
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.temporal_encoder = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_actions),
        )

    def forward(self, trajectory_features: torch.Tensor, trajectory_masks: torch.Tensor | None = None):
        """
        Args:
            trajectory_features: [B, G, T, N, D]
            trajectory_masks: [B, G, T, N], True means padded/invalid
        Returns:
            action_logits: [B, num_actions]
        """
        if trajectory_masks is None:
            frame_tokens = trajectory_features.mean(dim=(1, 3))
            frame_valid = torch.ones(
                frame_tokens.shape[:2],
                dtype=torch.bool,
                device=trajectory_features.device,
            )
        else:
            valid = (~trajectory_masks).to(trajectory_features.dtype)[..., None]
            denom = valid.sum(dim=(1, 3)).clamp(min=1.0)
            frame_tokens = (trajectory_features * valid).sum(dim=(1, 3)) / denom
            frame_valid = (~trajectory_masks).any(dim=(1, 3))

        if not frame_valid.any(dim=1).all():
            frame_valid = frame_valid.clone()
            frame_valid[~frame_valid.any(dim=1)] = True

        temporal_tokens = self.input_proj(self.input_norm(frame_tokens))
        temporal_tokens, _ = self.temporal_encoder(temporal_tokens)
        attention_logits = self.attention(temporal_tokens).squeeze(-1)
        attention_logits = attention_logits.masked_fill(~frame_valid, torch.finfo(attention_logits.dtype).min)
        attention_weights = attention_logits.softmax(dim=1)
        pooled = (temporal_tokens * attention_weights[..., None]).sum(dim=1)
        return self.classifier(pooled)


class MOTBird(nn.Module):
    def __init__(
            self,
            detr: nn.Module,
            detr_framework: str,
            only_detr: bool,
            trajectory_modeling: nn.Module,
            id_decoder: nn.Module,
            action_head: nn.Module = None,
            video_action_head: nn.Module = None,
            reid_head: nn.Module = None,
    ):
        super().__init__()
        self.detr = detr
        self.detr_framework = detr_framework
        self.only_detr = only_detr
        self.trajectory_modeling = trajectory_modeling
        self.id_decoder = id_decoder
        self.action_head = action_head
        self.video_action_head = video_action_head
        self.reid_head = reid_head

        if self.id_decoder is not None:
            self.num_id_vocabulary = self.id_decoder.num_id_vocabulary
        else:
            self.num_id_vocabulary = 1000

        return

    def forward(self, **kwargs):
        assert "part" in kwargs, "Parameter `part` is required for MOT-bird forward."
        match kwargs["part"]:
            case "detr":
                frames = kwargs["frames"]
                if "use_checkpoint" in kwargs:
                    return checkpoint(
                        self.detr, frames,
                        use_reentrant=False,
                    )
                else:
                    return self.detr(samples=frames)
            case "trajectory_modeling":
                seq_info = kwargs["seq_info"]
                return self.trajectory_modeling(seq_info)
            case "id_decoder":
                seq_info = kwargs["seq_info"]
                use_decoder_checkpoint = kwargs["use_decoder_checkpoint"] if "use_decoder_checkpoint" in kwargs else False
                return self.id_decoder(seq_info, use_decoder_checkpoint=use_decoder_checkpoint)
            case "action":
                seq_info = kwargs["seq_info"]
                return self.action_head(
                    trajectory_features=seq_info["trajectory_features"],
                    trajectory_masks=seq_info.get("trajectory_masks"),
                    trajectory_boxes=seq_info.get("trajectory_boxes"),
                )
            case "video_action":
                seq_info = kwargs["seq_info"]
                return self.video_action_head(
                    trajectory_features=seq_info["trajectory_features"],
                    trajectory_masks=seq_info.get("trajectory_masks"),
                )
            case "reid":
                seq_info = kwargs["seq_info"]
                return self.reid_head(seq_info)
            case _:
                raise NotImplementedError(f"MOT-bird forwarding doesn't support part={kwargs['part']}.")

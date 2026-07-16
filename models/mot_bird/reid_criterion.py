import torch
import torch.nn as nn
import torch.nn.functional as F


class AppearanceReIDCriterion(nn.Module):
    def __init__(
            self,
            num_id_vocabulary: int,
            ce_weight: float,
            supcon_weight: float,
            temperature: float,
            max_samples: int,
    ):
        super().__init__()
        self.num_id_vocabulary = num_id_vocabulary
        self.ce_weight = ce_weight
        self.supcon_weight = supcon_weight
        self.temperature = temperature
        self.max_samples = max_samples

    def forward(self, reid_outputs: dict, seq_info: dict) -> dict:
        embeddings, labels = self._collect_valid_samples(reid_outputs=reid_outputs, seq_info=seq_info)
        if embeddings.numel() == 0:
            zero = reid_outputs["unknown_embeddings"].sum() * 0.0
            return {
                "loss_reid": zero,
                "loss_reid_ce": zero,
                "loss_reid_supcon": zero,
                "reid_valid_samples": 0,
            }

        if self.max_samples > 0 and len(labels) > self.max_samples:
            sample_idxs = torch.randperm(len(labels), device=labels.device)[:self.max_samples]
            embeddings = embeddings[sample_idxs]
            labels = labels[sample_idxs]

        ce_loss = self._prototype_classification_loss(reid_outputs=reid_outputs, seq_info=seq_info) \
            if self.ce_weight > 0 else embeddings.sum() * 0.0
        supcon_loss = self._supervised_contrastive_loss(embeddings=embeddings, labels=labels) \
            if self.supcon_weight > 0 else embeddings.sum() * 0.0
        loss = ce_loss * self.ce_weight + supcon_loss * self.supcon_weight
        return {
            "loss_reid": loss,
            "loss_reid_ce": ce_loss,
            "loss_reid_supcon": supcon_loss,
            "reid_valid_samples": int(labels.numel()),
        }

    def _collect_valid_samples(self, reid_outputs: dict, seq_info: dict):
        trajectory_embeddings = reid_outputs["trajectory_embeddings"]
        trajectory_labels = seq_info["trajectory_id_labels"]
        trajectory_masks = seq_info["trajectory_masks"]

        unknown_embeddings = reid_outputs["unknown_embeddings"]
        unknown_labels = seq_info["unknown_id_labels"]
        unknown_masks = seq_info["unknown_masks"]

        embeddings = torch.cat([
            trajectory_embeddings.reshape(-1, trajectory_embeddings.shape[-1]),
            unknown_embeddings.reshape(-1, unknown_embeddings.shape[-1]),
        ], dim=0)
        labels = torch.cat([
            trajectory_labels.reshape(-1),
            unknown_labels.reshape(-1),
        ], dim=0)
        masks = torch.cat([
            trajectory_masks.reshape(-1),
            unknown_masks.reshape(-1),
        ], dim=0)
        valid = (~masks) & (labels >= 0) & (labels < self.num_id_vocabulary)
        return embeddings[valid], labels[valid]

    def _prototype_classification_loss(self, reid_outputs: dict, seq_info: dict):
        trajectory_embeddings = reid_outputs["trajectory_embeddings"]
        unknown_embeddings = reid_outputs["unknown_embeddings"]
        trajectory_labels = seq_info["trajectory_id_labels"]
        unknown_labels = seq_info["unknown_id_labels"]
        trajectory_masks = seq_info["trajectory_masks"]
        unknown_masks = seq_info["unknown_masks"]

        losses = []
        _B, _G = trajectory_embeddings.shape[:2]
        for b in range(_B):
            for g in range(_G):
                traj_embeds = trajectory_embeddings[b, g].reshape(-1, trajectory_embeddings.shape[-1])
                traj_labels = trajectory_labels[b, g].reshape(-1)
                traj_valid = (~trajectory_masks[b, g].reshape(-1)) \
                    & (traj_labels >= 0) & (traj_labels < self.num_id_vocabulary)
                unk_embeds = unknown_embeddings[b, g].reshape(-1, unknown_embeddings.shape[-1])
                unk_labels = unknown_labels[b, g].reshape(-1)
                unk_valid = (~unknown_masks[b, g].reshape(-1)) \
                    & (unk_labels >= 0) & (unk_labels < self.num_id_vocabulary)

                proto_labels = torch.unique(traj_labels[traj_valid])
                if proto_labels.numel() < 2:
                    continue

                prototypes = []
                for label in proto_labels:
                    prototypes.append(F.normalize(traj_embeds[traj_valid & (traj_labels == label)].mean(dim=0), p=2, dim=-1))
                prototypes = torch.stack(prototypes, dim=0)

                valid_unknown_idxs = torch.nonzero(unk_valid, as_tuple=False).flatten()
                cls_embeddings = []
                cls_targets = []
                for idx in valid_unknown_idxs.tolist():
                    target = torch.nonzero(proto_labels == unk_labels[idx], as_tuple=False).flatten()
                    if target.numel() == 0:
                        continue
                    cls_embeddings.append(unk_embeds[idx])
                    cls_targets.append(target[0])
                if not cls_embeddings:
                    continue

                cls_embeddings = torch.stack(cls_embeddings, dim=0)
                cls_targets = torch.stack(cls_targets, dim=0)
                logits = torch.matmul(cls_embeddings, prototypes.t()) / self.temperature
                losses.append(F.cross_entropy(logits, cls_targets))

        if not losses:
            return unknown_embeddings.sum() * 0.0
        return torch.stack(losses).mean()

    def _supervised_contrastive_loss(self, embeddings: torch.Tensor, labels: torch.Tensor):
        if embeddings.shape[0] <= 1:
            return embeddings.sum() * 0.0

        similarity = torch.matmul(embeddings, embeddings.t()) / self.temperature
        similarity = similarity - similarity.max(dim=1, keepdim=True).values.detach()

        eye = torch.eye(embeddings.shape[0], dtype=torch.bool, device=embeddings.device)
        logits_mask = ~eye
        positive_mask = (labels[:, None] == labels[None, :]) & logits_mask
        positive_count = positive_mask.sum(dim=1)
        valid_anchor = positive_count > 0
        if not valid_anchor.any():
            return embeddings.sum() * 0.0

        exp_similarity = torch.exp(similarity) * logits_mask.to(similarity.dtype)
        log_prob = similarity - torch.log(exp_similarity.sum(dim=1, keepdim=True).clamp_min(1e-12))
        per_anchor_loss = -(
            positive_mask.to(log_prob.dtype) * log_prob
        ).sum(dim=1) / positive_count.clamp_min(1).to(log_prob.dtype)
        return per_anchor_loss[valid_anchor].mean()


def build(config: dict):
    if not config.get("USE_REID_HEAD", False) or config.get("ONLY_DETR", False):
        return None
    return AppearanceReIDCriterion(
        num_id_vocabulary=config["NUM_ID_VOCABULARY"],
        ce_weight=config.get("REID_CE_WEIGHT", 0.2),
        supcon_weight=config.get("REID_SUPCON_WEIGHT", 1.0),
        temperature=config.get("REID_TEMPERATURE", 0.07),
        max_samples=config.get("REID_MAX_SAMPLES", 512),
    )

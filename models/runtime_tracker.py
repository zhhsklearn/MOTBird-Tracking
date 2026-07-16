
import torch
import einops
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from structures.instances import Instances
from structures.ordered_set import OrderedSet
from utils.misc import distributed_device
from utils.box_ops import box_cxcywh_to_xywh, box_cxcywh_to_xyxy, box_iou_union
from models.misc import get_model


class RuntimeTracker:
    def __init__(
            self,
            model,
            # Sequence infos:
            sequence_hw: tuple,
            # Inference settings:
            use_sigmoid: bool = False,
            assignment_protocol: str = "hungarian",
            miss_tolerance: int = 30,
            det_thresh: float = 0.5,
            newborn_thresh: float = 0.5,
            id_thresh: float = 0.1,
            area_thresh: int = 0,
            only_detr: bool = False,
            dtype: torch.dtype = torch.float32,
            use_association_fusion: bool = False,
            assoc_use_reid: bool = True,
            assoc_use_motion: bool = True,
            assoc_use_iou: bool = True,
            assoc_use_lost_memory: bool = True,
            assoc_id_weight: float = 1.0,
            assoc_reid_weight: float = 0.6,
            assoc_motion_weight: float = 0.5,
            assoc_iou_weight: float = 0.2,
            assoc_motion_sigma: float = 0.15,
            assoc_lost_thresh: float = 0.45,
            assoc_lost_memory: int = 40,
            assoc_motion_ema: float = 0.7,
    ):
        self.model = model
        self.model.eval()

        self.dtype = dtype

        # For FP16:
        if self.dtype != torch.float32:
            if self.dtype == torch.float16:
                self.model.half()
            else:
                raise NotImplementedError(f"Unsupported dtype {self.dtype}.")

        self.use_sigmoid = use_sigmoid
        self.assignment_protocol = assignment_protocol.lower()
        self.miss_tolerance = miss_tolerance
        self.det_thresh = det_thresh
        self.newborn_thresh = newborn_thresh
        self.id_thresh = id_thresh
        self.area_thresh = area_thresh
        self.only_detr = only_detr
        self.num_id_vocabulary = get_model(model).num_id_vocabulary
        self.use_association_fusion = use_association_fusion
        self.assoc_use_reid = assoc_use_reid
        self.assoc_use_motion = assoc_use_motion
        self.assoc_use_iou = assoc_use_iou
        self.assoc_use_lost_memory = assoc_use_lost_memory
        self.assoc_id_weight = assoc_id_weight
        self.assoc_reid_weight = assoc_reid_weight
        self.assoc_motion_weight = assoc_motion_weight
        self.assoc_iou_weight = assoc_iou_weight
        self.assoc_motion_sigma = assoc_motion_sigma
        self.assoc_lost_thresh = assoc_lost_thresh
        self.assoc_lost_memory = assoc_lost_memory
        self.assoc_motion_ema = assoc_motion_ema
        self.frame_idx = 0

        # Check for the legality of settings:
        assert self.assignment_protocol in ["hungarian", "id-max", "object-max", "object-priority", "id-priority"], \
            f"Assignment protocol {self.assignment_protocol} is not supported."

        self.bbox_unnorm = torch.tensor(
            [sequence_hw[1], sequence_hw[0], sequence_hw[1], sequence_hw[0]],
            dtype=dtype,
            device=distributed_device(),
        )

        # Trajectory fields:
        self.next_id = 0
        self.id_label_to_id = {}
        self.id_queue = OrderedSet()
        # Init id_queue:
        for i in range(self.num_id_vocabulary):
            self.id_queue.add(i)
        # All fields are in shape (T, N, ...)
        self.trajectory_features = torch.zeros(
            (0, 0, 256), dtype=dtype, device=distributed_device(),
        )
        self.trajectory_boxes = torch.zeros(
            (0, 0, 4), dtype=dtype, device=distributed_device(),
        )
        self.trajectory_id_labels = torch.zeros(
            (0, 0), dtype=torch.int64, device=distributed_device(),
        )
        self.trajectory_times = torch.zeros(
            (0, 0), dtype=dtype, device=distributed_device(),
        )
        self.trajectory_masks = torch.zeros(
            (0, 0), dtype=torch.bool, device=distributed_device(),
        )
        # self.trajectory_features = torch.zeros(())

        self.current_track_results = {}
        self.track_memory = {}
        self.lost_tracks = {}
        return

    @torch.no_grad()
    def update(self, image):
        detr_out = self.model(frames=image, part="detr")
        scores, categories, boxes, output_embeds = self._get_activate_detections(detr_out=detr_out)
        reid_embeddings = self._get_reid_embeddings(output_embeds=output_embeds)
        if self.only_detr:
            id_pred_labels = self.num_id_vocabulary * torch.ones(boxes.shape[0], dtype=torch.int64, device=boxes.device)
        else:
            id_pred_labels = self._get_id_pred_labels(
                boxes=boxes,
                output_embeds=output_embeds,
                reid_embeddings=reid_embeddings,
            )
        # Filter out illegal newborn detections:
        keep_idxs = (id_pred_labels != self.num_id_vocabulary) | (scores > self.newborn_thresh)
        scores = scores[keep_idxs]
        categories = categories[keep_idxs]
        boxes = boxes[keep_idxs]
        output_embeds = output_embeds[keep_idxs]
        reid_embeddings = reid_embeddings[keep_idxs] if reid_embeddings is not None else None
        id_pred_labels = id_pred_labels[keep_idxs]

        # A hack implementation, before assign new id labels, update the id_queue to ensure the uniqueness of id labels:
        n_activate_id_labels = 0
        n_newborn_targets = 0
        for _ in range(len(id_pred_labels)):
            if id_pred_labels[_].item() != self.num_id_vocabulary:
                n_activate_id_labels += 1
                self.id_queue.add(id_pred_labels[_].item())
            else:
                n_newborn_targets += 1

        # Make sure the length of newborn instances is less than the length of remaining IDs:
        reserved_lost_ids = set(self.lost_tracks.keys()) \
            if self.use_association_fusion and self.assoc_use_lost_memory else set()
        active_pred_ids = set([_.item() for _ in id_pred_labels if _.item() != self.num_id_vocabulary])
        n_reserved_ids = len(reserved_lost_ids - active_pred_ids)
        n_remaining_ids = max(0, len(self.id_queue) - n_activate_id_labels - n_reserved_ids)
        if n_newborn_targets > n_remaining_ids:
            keep_idxs = torch.ones(len(id_pred_labels), dtype=torch.bool, device=id_pred_labels.device)
            newborn_idxs = id_pred_labels == self.num_id_vocabulary
            newborn_keep_idxs = torch.ones(n_newborn_targets, dtype=torch.bool, device=id_pred_labels.device)
            newborn_keep_idxs[n_remaining_ids:] = False
            keep_idxs[newborn_idxs] = newborn_keep_idxs
            scores = scores[keep_idxs]
            categories = categories[keep_idxs]
            boxes = boxes[keep_idxs]
            output_embeds = output_embeds[keep_idxs]
            reid_embeddings = reid_embeddings[keep_idxs] if reid_embeddings is not None else None
            id_pred_labels = id_pred_labels[keep_idxs]
        pass

        # Assign new id labels:
        id_labels = self._assign_newborn_id_labels(pred_id_labels=id_pred_labels)

        if len(torch.unique(id_labels)) != len(id_labels):
            print(id_labels, id_labels.shape)
            exit(-1)

        # Update the results:
        self.current_track_results = {
            "score": scores,
            "category": categories,
            # "bbox": boxes * self.bbox_unnorm,
            "bbox": box_cxcywh_to_xywh(boxes) * self.bbox_unnorm,
            "id": torch.tensor(
                [self.id_label_to_id[_] for _ in id_labels.tolist()], dtype=torch.int64,
            ),
        }

        # Update id_queue:
        for _ in range(len(id_labels)):
            self.id_queue.add(id_labels[_].item())

        self._update_track_memory(boxes=boxes, reid_embeddings=reid_embeddings, id_labels=id_labels)

        # Update trajectory infos:
        self._update_trajectory_infos(boxes=boxes, output_embeds=output_embeds, id_labels=id_labels)

        # Filter out inactive tracks:
        self._filter_out_inactive_tracks()
        self.frame_idx += 1
        pass
        return

    def get_track_results(self):
        return self.current_track_results

    def _get_activate_detections(self, detr_out: dict):
        logits = detr_out["pred_logits"][0]
        boxes = detr_out["pred_boxes"][0]
        output_embeds = detr_out["outputs"][0]
        scores = logits.sigmoid()
        scores, categories = torch.max(scores, dim=-1)
        area = boxes[:, 2] * self.bbox_unnorm[2] * boxes[:, 3] * self.bbox_unnorm[3]
        activate_indices = (scores > self.det_thresh) & (area > self.area_thresh)
        # Selecting:
        # logits = logits[activate_indices]
        boxes = boxes[activate_indices]
        output_embeds = output_embeds[activate_indices]
        scores = scores[activate_indices]
        categories = categories[activate_indices]
        return scores, categories, boxes, output_embeds

    def _get_reid_embeddings(self, output_embeds: torch.Tensor):
        model = get_model(self.model)
        reid_head = getattr(model, "reid_head", None)
        if reid_head is None or output_embeds.shape[0] == 0:
            return None
        return reid_head.forward_features(output_embeds)

    def _get_id_pred_labels(
            self,
            boxes: torch.Tensor,
            output_embeds: torch.Tensor,
            reid_embeddings: torch.Tensor | None = None,
    ):
        if boxes.shape[0] == 0:
            return torch.zeros(0, dtype=torch.int64, device=boxes.device)
        if self.trajectory_features.shape[0] == 0:
            id_pred_labels = self.num_id_vocabulary * torch.ones(boxes.shape[0], dtype=torch.int64, device=boxes.device)
            if self.use_association_fusion and self.assoc_use_lost_memory:
                id_pred_labels = self._recover_lost_track_labels(
                    pred_id_labels=id_pred_labels,
                    boxes=boxes,
                    reid_embeddings=reid_embeddings,
                )
            return id_pred_labels
        else:
            # 1. prepare current infos:
            current_features = output_embeds[None, ...]     # (T, N, ...)
            current_boxes = boxes[None, ...]                # (T, N, 4)
            current_masks = torch.zeros((1, output_embeds.shape[0]), dtype=torch.bool, device=distributed_device())
            current_times = self.trajectory_times.shape[0] * torch.ones(
                (1, output_embeds.shape[0]), dtype=torch.int64, device=distributed_device(),
            )
            # 2. prepare seq_info:
            seq_info = {
                "trajectory_features": self.trajectory_features[None, None, ...],
                "trajectory_boxes": self.trajectory_boxes[None, None, ...],
                "trajectory_id_labels": self.trajectory_id_labels[None, None, ...],
                "trajectory_times": self.trajectory_times[None, None, ...],
                "trajectory_masks": self.trajectory_masks[None, None, ...],
                "unknown_features": current_features[None, None, ...],
                "unknown_boxes": current_boxes[None, None, ...],
                "unknown_masks": current_masks[None, None, ...],
                "unknown_times": current_times[None, None, ...],
            }
            # 3. forward:
            seq_info = self.model(seq_info=seq_info, part="trajectory_modeling")
            id_logits, _, _ = self.model(seq_info=seq_info, part="id_decoder")
            # 4. get scores:
            id_logits = id_logits[0, 0, 0]
            if not self.use_sigmoid:
                id_scores = id_logits.softmax(dim=-1)
            else:
                id_scores = id_logits.sigmoid()
            if self.use_association_fusion:
                id_scores = self._fuse_association_scores(
                    id_scores=id_scores,
                    boxes=boxes,
                    reid_embeddings=reid_embeddings,
                )
            # 5. assign id labels:
            id_labels = self._assign_id_labels(id_scores=id_scores)

            id_pred_labels = torch.tensor(id_labels, dtype=torch.int64, device=distributed_device())
            if self.use_association_fusion and self.assoc_use_lost_memory:
                id_pred_labels = self._recover_lost_track_labels(
                    pred_id_labels=id_pred_labels,
                    boxes=boxes,
                    reid_embeddings=reid_embeddings,
                )
            return id_pred_labels

    def _assign_id_labels(self, id_scores: torch.Tensor):
        # Different assignment protocols:
        match self.assignment_protocol:
            case "hungarian": return self._hungarian_assignment(id_scores=id_scores)
            case "object-max": return self._object_max_assignment(id_scores=id_scores)
            case "id-max": return self._id_max_assignment(id_scores=id_scores)
            # case "object-priority": return self._object_priority_assignment(id_scores=id_scores)
            case _: raise NotImplementedError

    def _assign_newborn_id_labels(self, pred_id_labels: torch.Tensor):
        # 1. how many newborn instances?
        n_newborns = (pred_id_labels == self.num_id_vocabulary).sum().item()
        if n_newborns == 0:
            return pred_id_labels
        else:
            # 2. get available id labels from id_queue:
            reserved_lost_ids = set(self.lost_tracks.keys()) \
                if self.use_association_fusion and self.assoc_use_lost_memory else set()
            id_queue_list = list(self.id_queue)
            available_ids = [_ for _ in id_queue_list if _ not in reserved_lost_ids]
            if len(available_ids) < n_newborns:
                available_ids += [_ for _ in id_queue_list if _ in reserved_lost_ids]
            newborn_id_labels = torch.tensor(
                available_ids[:n_newborns], dtype=torch.int64, device=distributed_device(),
            )
            # 3. make sure these id labels are not in trajectory infos:
            trajectory_remove_idxs = torch.zeros(
                self.trajectory_id_labels.shape[1], dtype=torch.bool, device=distributed_device(),
            )
            for _ in range(len(newborn_id_labels)):
                if self.trajectory_id_labels.shape[0] > 0:
                    trajectory_remove_idxs |= (self.trajectory_id_labels[0] == newborn_id_labels[_])
                if newborn_id_labels[_].item() in self.id_label_to_id:
                    self.id_label_to_id.pop(newborn_id_labels[_].item())
                if newborn_id_labels[_].item() in self.lost_tracks:
                    self.lost_tracks.pop(newborn_id_labels[_].item())
            # remove from trajectory infos:
            self.trajectory_features = self.trajectory_features[:, ~trajectory_remove_idxs]
            self.trajectory_boxes = self.trajectory_boxes[:, ~trajectory_remove_idxs]
            self.trajectory_id_labels = self.trajectory_id_labels[:, ~trajectory_remove_idxs]
            self.trajectory_times = self.trajectory_times[:, ~trajectory_remove_idxs]
            self.trajectory_masks = self.trajectory_masks[:, ~trajectory_remove_idxs]
            # 4. assign id labels to newborn instances:
            pred_id_labels[pred_id_labels == self.num_id_vocabulary] = newborn_id_labels
            # 5. update id infos:
            for _ in range(len(newborn_id_labels)):
                self.id_label_to_id[newborn_id_labels[_].item()] = self.next_id
                self.next_id += 1

            return pred_id_labels

    def _update_trajectory_infos(self, boxes: torch.Tensor, output_embeds: torch.Tensor, id_labels: torch.Tensor):
        # 1. cut trajectory infos:
        self.trajectory_features = self.trajectory_features[-self.miss_tolerance + 2:, ...]
        self.trajectory_boxes = self.trajectory_boxes[-self.miss_tolerance + 2:, ...]
        self.trajectory_id_labels = self.trajectory_id_labels[-self.miss_tolerance + 2:, ...]
        self.trajectory_times = self.trajectory_times[-self.miss_tolerance + 2:, ...]
        self.trajectory_masks = self.trajectory_masks[-self.miss_tolerance + 2:, ...]
        # 2. find out all new instances:
        already_id_labels = set(self.trajectory_id_labels[0].tolist() if self.trajectory_id_labels.shape[0] > 0 else [])
        _id_labels = set(id_labels.tolist())
        newborn_id_labels = _id_labels - already_id_labels
        # 3. add newborn instances to trajectory infos:
        if len(newborn_id_labels) > 0:
            newborn_id_labels = torch.tensor(list(newborn_id_labels), dtype=torch.int64, device=distributed_device())
            _T = self.trajectory_id_labels.shape[0]
            _N = len(newborn_id_labels)
            _id_labels = einops.repeat(newborn_id_labels, 'n -> t n', t=_T)
            _boxes = torch.zeros((_T, _N, 4), dtype=self.dtype, device=distributed_device())
            _times = einops.repeat(
                torch.arange(_T, dtype=torch.int64, device=distributed_device()), 't -> t n', n=_N,
            )
            _features = torch.zeros(
                (_T, _N, 256), dtype=self.dtype, device=distributed_device(),
            )
            _masks = torch.ones((_T, _N), dtype=torch.bool, device=distributed_device())
            # 3.1. padding to trajectory infos:
            self.trajectory_id_labels = torch.cat([self.trajectory_id_labels, _id_labels], dim=1)
            self.trajectory_boxes = torch.cat([self.trajectory_boxes, _boxes], dim=1)
            self.trajectory_times = torch.cat([self.trajectory_times, _times], dim=1)
            self.trajectory_features = torch.cat([self.trajectory_features, _features], dim=1)
            self.trajectory_masks = torch.cat([self.trajectory_masks, _masks], dim=1)
        # 4. update trajectory infos:
        _N = self.trajectory_id_labels.shape[1]
        current_id_labels = self.trajectory_id_labels[0] if self.trajectory_id_labels.shape[0] > 0 else id_labels
        current_features = torch.zeros((_N, 256), dtype=self.dtype, device=distributed_device())
        current_boxes = torch.zeros((_N, 4), dtype=self.dtype, device=distributed_device())
        current_times = self.trajectory_id_labels.shape[0] * torch.ones((_N,), dtype=torch.int64, device=distributed_device())
        current_masks = torch.ones((_N,), dtype=torch.bool, device=distributed_device())
        # 4.1. find out the same id labels (matching):
        indices = torch.eq(current_id_labels[:, None], id_labels[None, :]).nonzero(as_tuple=False)
        current_idxs = indices[:, 0]
        idxs = indices[:, 1]
        # 4.2. fill in the infos:
        current_id_labels[current_idxs] = id_labels[idxs]
        current_features[current_idxs] = output_embeds[idxs]
        current_boxes[current_idxs] = boxes[idxs]
        current_masks[current_idxs] = False
        # 4.3. cat to trajectory infos:
        self.trajectory_features = torch.cat([self.trajectory_features, current_features[None, ...]], dim=0).contiguous()
        self.trajectory_boxes = torch.cat([self.trajectory_boxes, current_boxes[None, ...]], dim=0).contiguous()
        self.trajectory_id_labels = torch.cat([self.trajectory_id_labels, current_id_labels[None, ...]], dim=0).contiguous()
        self.trajectory_times = torch.cat([self.trajectory_times, current_times[None, ...]], dim=0).contiguous()
        self.trajectory_masks = torch.cat([self.trajectory_masks, current_masks[None, ...]], dim=0).contiguous()
        # 4.4. a hack implementation to fix "times":
        self.trajectory_times = einops.repeat(
            torch.arange(self.trajectory_times.shape[0], dtype=torch.int64, device=distributed_device()),
            't -> t n', n=self.trajectory_times.shape[1],
        ).contiguous().clone()
        return

    def _filter_out_inactive_tracks(self):
        is_active = torch.sum((~self.trajectory_masks).to(torch.int64), dim=0) > 0
        self.trajectory_features = self.trajectory_features[:, is_active]
        self.trajectory_boxes = self.trajectory_boxes[:, is_active]
        self.trajectory_id_labels = self.trajectory_id_labels[:, is_active]
        self.trajectory_times = self.trajectory_times[:, is_active]
        self.trajectory_masks = self.trajectory_masks[:, is_active]
        return

    def _update_track_memory(
            self,
            boxes: torch.Tensor,
            reid_embeddings: torch.Tensor | None,
            id_labels: torch.Tensor,
    ):
        current_id_set = set(id_labels.tolist())
        for idx, id_label in enumerate(id_labels.tolist()):
            curr_box = boxes[idx].detach()
            curr_reid = reid_embeddings[idx].detach() if reid_embeddings is not None else None
            prev_info = self.track_memory.get(id_label)
            reid_history = list(prev_info.get("reid_history", [])) if prev_info is not None else []
            use_temporal_reid = self._use_temporal_reid_memory()
            if prev_info is not None:
                delta = max(1, self.frame_idx - prev_info.get("last_frame", self.frame_idx - 1))
                velocity = (curr_box - prev_info["box"]) / float(delta)
                prev_velocity = prev_info.get("velocity")
                if prev_velocity is not None:
                    velocity = self.assoc_motion_ema * prev_velocity + (1.0 - self.assoc_motion_ema) * velocity
            else:
                velocity = torch.zeros_like(curr_box)
            if curr_reid is not None:
                if use_temporal_reid:
                    reid_history.append(curr_reid)
                    reid_history = reid_history[-self._reid_history_length():]
                    curr_reid = self._aggregate_reid_history(reid_history)
                elif prev_info is not None and prev_info.get("reid") is not None:
                    curr_reid = F.normalize(0.8 * prev_info["reid"] + 0.2 * curr_reid, p=2, dim=-1)
                    reid_history = []
            elif prev_info is not None:
                curr_reid = prev_info.get("reid")
                if not use_temporal_reid:
                    reid_history = []
            self.track_memory[id_label] = {
                "box": curr_box,
                "velocity": velocity.detach(),
                "reid": curr_reid,
                "reid_history": reid_history,
                "missed": 0,
                "last_frame": self.frame_idx,
            }
            if id_label in self.lost_tracks:
                self.lost_tracks.pop(id_label)

        for id_label in list(self.track_memory.keys()):
            if id_label in current_id_set:
                continue
            info = self.track_memory[id_label]
            info["missed"] = info.get("missed", 0) + 1
            if self.use_association_fusion and self.assoc_use_lost_memory and info["missed"] <= self.assoc_lost_memory:
                self.lost_tracks[id_label] = {k: v for k, v in info.items()}
            if info["missed"] > max(self.miss_tolerance, self.assoc_lost_memory):
                self.track_memory.pop(id_label)

        for id_label in list(self.lost_tracks.keys()):
            if self.lost_tracks[id_label].get("missed", 0) > self.assoc_lost_memory:
                self.lost_tracks.pop(id_label)
        return

    def _use_temporal_reid_memory(self) -> bool:
        model = get_model(self.model)
        reid_head = getattr(model, "reid_head", None)
        return bool(getattr(reid_head, "use_temporal", False))

    def _reid_history_length(self) -> int:
        model = get_model(self.model)
        reid_head = getattr(model, "reid_head", None)
        return max(1, int(getattr(reid_head, "temporal_k", 5)))

    def _aggregate_reid_history(self, reid_history: list[torch.Tensor]) -> torch.Tensor | None:
        if not reid_history:
            return None
        history_embeddings = torch.stack([embedding.detach() for embedding in reid_history], dim=0)
        model = get_model(self.model)
        reid_head = getattr(model, "reid_head", None)
        if reid_head is not None and hasattr(reid_head, "aggregate_history_embeddings"):
            return reid_head.aggregate_history_embeddings(
                history_embeddings,
                current_embedding=history_embeddings[-1],
            ).detach()
        return F.normalize(history_embeddings.mean(dim=0), p=2, dim=-1).detach()

    def _fuse_association_scores(
            self,
            id_scores: torch.Tensor,
            boxes: torch.Tensor,
            reid_embeddings: torch.Tensor | None,
    ):
        if id_scores.numel() == 0:
            return id_scores
        active_id_labels = self._active_id_labels()
        if len(active_id_labels) == 0:
            return id_scores

        fused_scores = id_scores.clone()
        for id_label in active_id_labels:
            if id_label >= self.num_id_vocabulary:
                continue
            memory = self.track_memory.get(id_label)
            if memory is None:
                continue
            score_terms = [id_scores[:, id_label] * self.assoc_id_weight]
            weight_sum = self.assoc_id_weight
            if self.assoc_use_reid and reid_embeddings is not None and memory.get("reid") is not None:
                reid_scores = torch.matmul(reid_embeddings, memory["reid"].to(reid_embeddings.device))
                reid_scores = ((reid_scores + 1.0) * 0.5).clamp(0.0, 1.0)
                score_terms.append(reid_scores * self.assoc_reid_weight)
                weight_sum += self.assoc_reid_weight
            if self.assoc_use_motion and memory.get("box") is not None:
                motion_scores = self._motion_scores(boxes=boxes, memory=memory)
                score_terms.append(motion_scores * self.assoc_motion_weight)
                weight_sum += self.assoc_motion_weight
            if self.assoc_use_iou and memory.get("box") is not None:
                iou_scores = self._iou_scores(boxes=boxes, memory=memory)
                score_terms.append(iou_scores * self.assoc_iou_weight)
                weight_sum += self.assoc_iou_weight
            fused_scores[:, id_label] = torch.stack(score_terms, dim=0).sum(dim=0) / max(weight_sum, 1e-6)
        return fused_scores

    def _recover_lost_track_labels(
            self,
            pred_id_labels: torch.Tensor,
            boxes: torch.Tensor,
            reid_embeddings: torch.Tensor | None,
    ):
        newborn_idxs = torch.nonzero(pred_id_labels == self.num_id_vocabulary, as_tuple=False).flatten()
        if len(newborn_idxs) == 0 or len(self.lost_tracks) == 0:
            return pred_id_labels

        active_ids = set(pred_id_labels[pred_id_labels != self.num_id_vocabulary].tolist())
        lost_items = [(k, v) for k, v in self.lost_tracks.items() if k not in active_ids]
        if len(lost_items) == 0:
            return pred_id_labels

        score_rows = []
        for cand_idx in newborn_idxs.tolist():
            cand_scores = []
            cand_box = boxes[cand_idx:cand_idx + 1]
            cand_reid = reid_embeddings[cand_idx:cand_idx + 1] if reid_embeddings is not None else None
            for _, memory in lost_items:
                terms = []
                weights = []
                if self.assoc_use_reid and cand_reid is not None and memory.get("reid") is not None:
                    reid_score = torch.matmul(cand_reid, memory["reid"].to(cand_reid.device)).squeeze(0)
                    terms.append(((reid_score + 1.0) * 0.5).clamp(0.0, 1.0) * self.assoc_reid_weight)
                    weights.append(self.assoc_reid_weight)
                if self.assoc_use_motion and memory.get("box") is not None:
                    terms.append(self._motion_scores(boxes=cand_box, memory=memory).squeeze(0) * self.assoc_motion_weight)
                    weights.append(self.assoc_motion_weight)
                if self.assoc_use_iou and memory.get("box") is not None:
                    terms.append(self._iou_scores(boxes=cand_box, memory=memory).squeeze(0) * self.assoc_iou_weight)
                    weights.append(self.assoc_iou_weight)
                if terms:
                    cand_scores.append(torch.stack(terms).sum() / max(sum(weights), 1e-6))
                else:
                    cand_scores.append(torch.tensor(0.0, dtype=boxes.dtype, device=boxes.device))
            score_rows.append(torch.stack(cand_scores))

        score_matrix = torch.stack(score_rows)
        match_rows, match_cols = linear_sum_assignment((1.0 - score_matrix).cpu())
        assigned_lost_ids = set()
        for row, col in zip(match_rows, match_cols):
            score = score_matrix[row, col].item()
            lost_id = lost_items[col][0]
            if score < self.assoc_lost_thresh or lost_id in assigned_lost_ids:
                continue
            pred_id_labels[newborn_idxs[row]] = lost_id
            assigned_lost_ids.add(lost_id)
        return pred_id_labels

    def _active_id_labels(self):
        if self.trajectory_id_labels.shape[0] == 0 or self.trajectory_id_labels.shape[1] == 0:
            return set()
        return set(self.trajectory_id_labels[0].tolist())

    def _predict_box(self, memory: dict):
        box = memory["box"].to(distributed_device())
        velocity = memory.get("velocity")
        if velocity is None:
            velocity = torch.zeros_like(box)
        else:
            velocity = velocity.to(box.device)
        delta = max(1, self.frame_idx - memory.get("last_frame", self.frame_idx))
        return (box + velocity * float(delta)).clamp(0.0, 1.0)

    def _motion_scores(self, boxes: torch.Tensor, memory: dict):
        pred_box = self._predict_box(memory=memory).to(boxes.device)
        center_delta = boxes[:, :2] - pred_box[None, :2]
        distance = torch.linalg.norm(center_delta, dim=-1)
        return torch.exp(-0.5 * (distance / max(self.assoc_motion_sigma, 1e-6)) ** 2).clamp(0.0, 1.0)

    def _iou_scores(self, boxes: torch.Tensor, memory: dict):
        pred_box = self._predict_box(memory=memory).to(boxes.device)
        cand_xyxy = box_cxcywh_to_xyxy(boxes)
        pred_xyxy = box_cxcywh_to_xyxy(pred_box[None, :])
        iou, _ = box_iou_union(cand_xyxy, pred_xyxy)
        return iou[:, 0].clamp(0.0, 1.0)

    def _hungarian_assignment(self, id_scores: torch.Tensor):
        id_labels = list()  # final ID labels
        if len(id_scores) > 1:
            id_scores_newborn_repeat = id_scores[:, -1:].repeat(1, len(id_scores) - 1)
            id_scores = torch.cat((id_scores, id_scores_newborn_repeat), dim=-1)
        trajectory_id_labels_set = set(self.trajectory_id_labels[0].tolist())
        match_rows, match_cols = linear_sum_assignment(1 - id_scores.cpu())
        for _ in range(len(match_rows)):
            _id = match_cols[_]
            if _id not in trajectory_id_labels_set:
                id_labels.append(self.num_id_vocabulary)
            elif _id >= self.num_id_vocabulary:
                id_labels.append(self.num_id_vocabulary)
            elif id_scores[match_rows[_], _id] < self.id_thresh:
                id_labels.append(self.num_id_vocabulary)
            else:
                id_labels.append(_id)
        return id_labels

    def _object_max_assignment(self, id_scores: torch.Tensor):
        id_labels = list()  # final ID labels
        trajectory_id_labels_set = set(self.trajectory_id_labels[0].tolist())   # all tracked ID labels

        object_max_confs, object_max_id_labels = torch.max(id_scores, dim=-1)   # get the target ID labels and confs
        # Get the max confs of each ID label:
        id_max_confs = dict()
        for conf, id_label in zip(object_max_confs.tolist(), object_max_id_labels.tolist()):
            if id_label not in id_max_confs:
                id_max_confs[id_label] = conf
            else:
                # if conf == id_max_confs[id_label]:  # a very rare case
                #     conf = conf - 0.0001
                id_max_confs[id_label] = max(id_max_confs[id_label], conf)
        if self.num_id_vocabulary in id_max_confs:
            id_max_confs[self.num_id_vocabulary] = 0.0  # special token

        # Assign ID labels:
        for _ in range(len(object_max_id_labels)):
            if object_max_id_labels[_].item() not in trajectory_id_labels_set:         # not in tracked IDs -> newborn
                id_labels.append(self.num_id_vocabulary)
            else:
                _id_label = object_max_id_labels[_].item()
                _conf = object_max_confs[_].item()
                if _conf < self.id_thresh or _conf < id_max_confs[_id_label]:  # low conf or not the max conf -> newborn
                    id_labels.append(self.num_id_vocabulary)
                elif _id_label in id_labels:
                    id_labels.append(self.num_id_vocabulary)
                else:                                                          # normal case
                    id_labels.append(_id_label)

        return id_labels

    def _id_max_assignment(self, id_scores: torch.Tensor):
        id_labels = [self.num_id_vocabulary] * len(id_scores)  # final ID labels
        trajectory_id_labels_set = set(self.trajectory_id_labels[0].tolist())   # all tracked ID labels

        id_max_confs, id_max_obj_idxs = torch.max(id_scores, dim=0)
        # Get the max confs of each object:
        object_max_confs = dict()
        for conf, object_idx in zip(id_max_confs.tolist(), id_max_obj_idxs.tolist()):
            if object_idx not in object_max_confs:
                object_max_confs[object_idx] = conf
            else:
                if conf == object_max_confs[object_idx]:    # a very rare case
                    conf = conf - 0.0001
                object_max_confs[object_idx] = max(object_max_confs[object_idx], conf)

        # Assign ID labels:
        for _ in range(len(id_max_obj_idxs)):
            _obj_idx, _id_label, _conf = id_max_obj_idxs[_].item(), _, id_max_confs[_].item()
            if _conf < self.id_thresh or _conf < object_max_confs[_obj_idx]:
                pass
            elif _id_label not in trajectory_id_labels_set:
                pass
            else:
                id_labels[_obj_idx] = _id_label

        return id_labels

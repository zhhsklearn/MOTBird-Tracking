import os
import math
import copy
import subprocess
import sys
import json
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import torch
import einops
from accelerate import Accelerator
from accelerate.state import PartialState
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import MultiStepLR
from collections import defaultdict
from torchvision.transforms import v2
from typing import Any, Generator, List

from models.mot_bird import build as build_mot_bird
from models.mot_bird.id_criterion import build as build_id_criterion
from models.mot_bird.reid_criterion import build as build_reid_criterion
from runtime_option import runtime_option
from utils.misc import yaml_to_dict, set_seed
from configs.util import load_super_config, update_config
from log.logger import Logger
from data import build_dataset
from data.naive_sampler import NaiveSampler
from data.util import collate_fn
from log.log import TPS, Metrics
from models.misc import load_detr_pretrain, save_checkpoint, load_checkpoint
from models.misc import get_model
from utils.nested_tensor import NestedTensor


def train_engine(config: dict):
    # Init some settings:
    assert "EXP_NAME" in config and config["EXP_NAME"] is not None, "Please set the experiment name."
    outputs_dir = config["OUTPUTS_DIR"] if config["OUTPUTS_DIR"] is not None \
        else os.path.join("./outputs/", config["EXP_NAME"])

    # Init Accelerator at beginning:
    mixed_precision = "no" if config.get("FORCE_FP32", False) else config.get("MIXED_PRECISION", "fp16")
    accelerator = Accelerator(mixed_precision=mixed_precision)
    state = PartialState()
    # Also, we set the seed:
    set_seed(config["SEED"])
    # Set the sharing strategy (to avoid error: too many open files):
    torch.multiprocessing.set_sharing_strategy('file_system')   # if not, raise error: too many open files.

    # Init Logger:
    logger = Logger(
        logdir=os.path.join(outputs_dir, "train"),
        use_wandb=config["USE_WANDB"],
        config=config,
        exp_owner=config["EXP_OWNER"],
        exp_project=config["EXP_PROJECT"],
        exp_group=config["EXP_GROUP"],
        exp_name=config["EXP_NAME"],
    )
    logger.info(f"We init the logger at {logger.logdir}.")
    if config["USE_WANDB"] is False:
        logger.warning("The wandb is not used in this experiment.")
    logger.info(f"The distributed type is {state.distributed_type}. mixed_precision={mixed_precision}.")
    logger.config(config=config)

    # Build training dataset:
    train_dataset = build_dataset(config=config)
    logger.dataset(train_dataset)
    # Build training data sampler:
    if "DATASET_WEIGHTS" in config:
        data_weights = defaultdict(lambda: defaultdict())
        for _ in range(len(config["DATASET_WEIGHTS"])):
            data_weights[config["DATASETS"][_]][config["DATASET_SPLITS"][_]] = config["DATASET_WEIGHTS"][_]
        data_weights = dict(data_weights)
    else:
        data_weights = None
    train_sampler = NaiveSampler(
        data_source=train_dataset,
        sample_steps=config["SAMPLE_STEPS"],
        sample_lengths=config["SAMPLE_LENGTHS"],
        sample_intervals=config["SAMPLE_INTERVALS"],
        length_per_iteration=config["LENGTH_PER_ITERATION"],
        data_weights=data_weights,
    )
    # Build training data loader:
    train_dataloader = DataLoader(
        dataset=train_dataset,
        sampler=train_sampler,
        batch_size=config["BATCH_SIZE"],
        num_workers=config["NUM_WORKERS"],
        prefetch_factor=config.get("PREFETCH_FACTOR", None) if config["NUM_WORKERS"] > 0 else None,
        collate_fn=collate_fn,
        pin_memory=True,
        persistent_workers=True if config["NUM_WORKERS"] > 0 else False,
    )

    # Init the training states:
    train_states = {
        "start_epoch": 0,
        "global_step": 0,
        "epoch": 0,
        "epoch_step": 0,
    }

    # Build MOT-bird model:
    model, detr_criterion = build_mot_bird(config=config)
    # Load the pre-trained DETR:
    load_detr_pretrain(
        model=model, pretrain_path=config["DETR_PRETRAIN"], num_classes=config["NUM_CLASSES"],
        default_class_idx=config["DETR_DEFAULT_CLASS_IDX"] if "DETR_DEFAULT_CLASS_IDX" in config else None,
    )
    logger.success(
        log=f"Load the pre-trained DETR from '{config['DETR_PRETRAIN']}'. "
    )
    # Build Loss Function:
    id_criterion = build_id_criterion(config=config)
    reid_criterion = build_reid_criterion(config=config)

    if config.get("ACTION_FOCAL_ALPHA", None) in [None, "auto"]:
        config["ACTION_FOCAL_ALPHA"] = build_action_alpha_from_dataset(config=config, logger=logger)

    # Build Optimizer:
    if config["DETR_NUM_TRAIN_FRAMES"] == 0:
        for n, p in model.named_parameters():
            if "detr" in n:
                p.requires_grad = False     # only train the MOT-bird part.
    if config.get("VIDEO_ACTION_HEAD_ONLY", False) and config.get("ACTION_HEAD_ONLY", False):
        raise ValueError("VIDEO_ACTION_HEAD_ONLY and ACTION_HEAD_ONLY cannot both be true.")
    if config.get("ACTION_HEAD_ONLY", False):
        freeze_except_action_head(model)
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        logger.info(
            log=f"ACTION_HEAD_ONLY=True, trainable tensors={len(trainable)}: {trainable}"
        )
    elif config.get("VIDEO_ACTION_HEAD_ONLY", False):
        freeze_except_video_action_head(model)
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        logger.info(
            log=f"VIDEO_ACTION_HEAD_ONLY=True, trainable tensors={len(trainable)}: {trainable}"
        )
    param_groups = get_param_groups(model, config)
    optimizer = AdamW(
        params=param_groups,
        lr=config["LR"],
        weight_decay=config["WEIGHT_DECAY"],
    )
    scheduler = MultiStepLR(
        optimizer=optimizer,
        milestones=config["SCHEDULER_MILESTONES"],
        gamma=config["SCHEDULER_GAMMA"],
    )

    # Other infos:
    only_detr = config["ONLY_DETR"]

    # Resuming:
    if config["RESUME_MODEL"] is not None:
        load_checkpoint(
            model=model,
            path=config["RESUME_MODEL"],
            optimizer=optimizer if config["RESUME_OPTIMIZER"] else None,
            scheduler=scheduler if config["RESUME_SCHEDULER"] else None,
            states=train_states if config.get("RESUME_STATES", True) else None,
            strict=not config.get("ALLOW_PARTIAL_RESUME", False),
        )
        # Align the scheduler only when we intentionally did not restore it.
        if not config["RESUME_SCHEDULER"]:
            for _ in range(0, train_states["start_epoch"]):
                scheduler.step()
        logger.success(
            log=f"Resume the model from '{config['RESUME_MODEL']}', "
                f"optimizer={config['RESUME_OPTIMIZER']}, "
                f"scheduler={config['RESUME_SCHEDULER']}, "
                f"resume_states={config.get('RESUME_STATES', True)}, "
                f"states={train_states}. "
                f"Start from epoch {train_states['start_epoch']}, step {train_states['global_step']}."
        )

    train_dataloader, model, optimizer = accelerator.prepare(
        train_dataloader, model, optimizer,
        # device_placement=[False]        # whether to place the data on the device
    )

    for epoch in range(train_states["start_epoch"], config["EPOCHS"]):
        train_states["start_epoch"] = epoch
        train_states["epoch"] = epoch
        train_states["epoch_step"] = 0
        logger.info(log=f"Start training epoch {epoch}.")
        epoch_start_timestamp = TPS.timestamp()
        # Prepare the sampler for the current epoch:
        train_sampler.prepare_for_epoch(epoch=epoch)
        # Train one epoch:
        train_metrics = train_one_epoch(
            accelerator=accelerator,
            logger=logger,
            states=train_states,
            epoch=epoch,
            dataloader=train_dataloader,
            model=model,
            detr_criterion=detr_criterion,
            id_criterion=id_criterion,
            reid_criterion=reid_criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            only_detr=only_detr,
            lr_warmup_epochs=config["LR_WARMUP_EPOCHS"],
            lr_warmup_tgt_lr=config["LR"],
            detr_num_train_frames=config["DETR_NUM_TRAIN_FRAMES"],
            detr_num_checkpoint_frames=config["DETR_NUM_CHECKPOINT_FRAMES"],
            detr_criterion_batch_len=config.get("DETR_CRITERION_BATCH_LEN", 10),
            use_decoder_checkpoint=config["USE_DECODER_CHECKPOINT"],
            accumulate_steps=config["ACCUMULATE_STEPS"],
            separate_clip_norm=config.get("SEPARATE_CLIP_NORM", True),
            max_clip_norm=config.get("MAX_CLIP_NORM", 0.1),
            use_accelerate_clip_norm=config.get("USE_ACCELERATE_CLIP_NORM", True),
            save_checkpoint_per_steps=config.get("SAVE_CHECKPOINT_PER_STEPS", 0),
            max_steps_per_epoch=config.get("MAX_STEPS_PER_EPOCH", None),
            # For multi last checkpoints:
            outputs_dir=outputs_dir,
            is_last_epochs=(epoch == config["EPOCHS"] - 1),
            multi_last_checkpoints=config["MULTI_LAST_CHECKPOINTS"],
            # Action classification:
            action_loss_weight=config.get("ACTION_LOSS_WEIGHT", 0.0),
            video_action_loss_weight=config.get("VIDEO_ACTION_LOSS_WEIGHT", config.get("ACTION_LOSS_WEIGHT", 0.0)),
            action_focal_alpha=config.get("ACTION_FOCAL_ALPHA", None),
            action_focal_gamma=config.get("ACTION_FOCAL_GAMMA", 2.0),
            reid_loss_weight=config.get("REID_LOSS_WEIGHT", 1.0),
            video_action_head_only=config.get("VIDEO_ACTION_HEAD_ONLY", False),
            action_head_only=config.get("ACTION_HEAD_ONLY", False),
        )

        # Get learning rate:
        lr = optimizer.state_dict()["param_groups"][-1]["lr"]
        train_metrics["lr"].update(lr)
        train_metrics["lr"].sync()
        time_per_epoch = TPS.format(TPS.timestamp() - epoch_start_timestamp)
        logger.metrics(
            log=f"[Finish epoch: {epoch}] [Time: {time_per_epoch}] ",
            metrics=train_metrics,
            fmt="{global_average:.4f}",
            statistic="global_average",
            global_step=train_states["global_step"],
            prefix="epoch",
            x_axis_step=epoch,
            x_axis_name="epoch",
        )

        train_states["start_epoch"] = epoch + 1
        train_states["epoch_step"] = 0
        # Save checkpoint:
        if (epoch + 1) % config["SAVE_CHECKPOINT_PER_EPOCH"] == 0:
            save_checkpoint(
                model=model,
                path=os.path.join(outputs_dir, f"checkpoint_{epoch}.pth"),
                states=train_states,
                optimizer=optimizer,
                scheduler=scheduler,
                only_detr=only_detr,
            )

        logger.success(log=f"Finish training epoch {epoch}.")
        # Prepare for next step:
        scheduler.step()
    pass


def run_post_training_eval(config: dict, outputs_dir: str):
    if not config.get("AUTO_EVAL_AFTER_TRAIN", False):
        return

    final_checkpoint = os.path.join(outputs_dir, f"checkpoint_{config['EPOCHS'] - 1}.pth")
    latest_checkpoint = os.path.join(outputs_dir, "checkpoint_latest.pth")
    inference_model = final_checkpoint if os.path.exists(final_checkpoint) else latest_checkpoint
    if not os.path.exists(inference_model):
        print(f"[WARNING] Skip auto evaluation because no checkpoint was found in {outputs_dir}")
        return

    eval_config = copy.deepcopy(config)
    eval_config["INFERENCE_MODEL"] = inference_model
    eval_config["OUTPUTS_DIR"] = outputs_dir
    child_env = os.environ.copy()
    child_env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    child_env.setdefault("MKL_SERVICE_FORCE_INTEL", "1")
    config_path = os.path.join(outputs_dir, "train", "config.yaml")

    submit_cmd = [
        sys.executable,
        "submit_and_evaluate.py",
        "--config-path", config_path,
        "--inference-model", inference_model,
        "--outputs-dir", outputs_dir,
        "--inference-dataset", eval_config["INFERENCE_DATASET"],
        "--inference-split", eval_config["INFERENCE_SPLIT"],
    ]
    try:
        subprocess.run(submit_cmd, check=True, env=child_env)
    except Exception as exc:
        print(f"[WARNING] Failed to run submit_and_evaluate after training: {exc}")
        return

    model_name = os.path.splitext(os.path.basename(inference_model))[0]
    tracker_dir = os.path.join(
        outputs_dir,
        "submit",
        eval_config["INFERENCE_GROUP"],
        eval_config["INFERENCE_DATASET"],
        eval_config["INFERENCE_SPLIT"],
        model_name,
        "tracker",
    )
    eval_output_dir = os.path.join(
        outputs_dir,
        "eval",
        eval_config["INFERENCE_DATASET"],
        eval_config["INFERENCE_SPLIT"],
        model_name,
    )
    eval_cmd = [
        sys.executable,
        "evaluate_detection.py",
        "--dataset-root", os.path.join(eval_config["DATA_ROOT"], eval_config["INFERENCE_DATASET"]),
        "--split", eval_config["INFERENCE_SPLIT"],
        "--tracker-dir", tracker_dir,
        "--output-dir", eval_output_dir,
        "--iou-thresh", str(eval_config.get("AUTO_EVAL_IOU_THRESH", 0.5)),
        "--max-preview-sequences", str(eval_config.get("AUTO_EVAL_PREVIEW_SEQUENCES", 5)),
        "--max-preview-frames", str(eval_config.get("AUTO_EVAL_PREVIEW_FRAMES", 8)),
    ]
    try:
        subprocess.run(eval_cmd, check=True, env=child_env)
    except Exception as exc:
        print(f"[WARNING] Failed to run detection metrics after training: {exc}")


def freeze_except_video_action_head(model):
    for name, param in model.named_parameters():
        param.requires_grad = "video_action_head" in name
    return


def freeze_except_action_head(model):
    for name, param in model.named_parameters():
        param.requires_grad = "action_head" in name
    return


def build_action_alpha_from_dataset(config: dict, logger=None):
    if not config.get("USE_VIDEO_ACTION_CLASSIFIER", False) and not config.get("USE_ACTION_CLASSIFIER", False):
        return None

    num_classes = int(config.get("NUM_ACTION_CLASSES", 0))
    if num_classes <= 0:
        return None

    counts = torch.zeros(num_classes, dtype=torch.float32)
    for dataset, split in zip(config.get("DATASETS", []), config.get("DATASET_SPLITS", [])):
        dataset_dir = os.path.join(config["DATA_ROOT"], dataset)
        classes_path = os.path.join(dataset_dir, "action_classes.json")
        action_source = config.get("ACTION_ALPHA_SOURCE")
        if action_source is None:
            action_source = "bird" if config.get("USE_ACTION_CLASSIFIER", False) else "sequence"
        actions_path = os.path.join(
            dataset_dir,
            "bird_actions.json" if action_source == "bird" else "sequence_actions.json",
        )
        seqmap_path = os.path.join(dataset_dir, f"{split}_seqmap.txt")
        if not (os.path.exists(classes_path) and os.path.exists(actions_path) and os.path.exists(seqmap_path)):
            continue
        with open(classes_path, "r", encoding="utf-8") as f:
            action_classes = json.load(f)
        with open(actions_path, "r", encoding="utf-8") as f:
            sequence_actions = json.load(f)
        class_to_idx = {name: idx for idx, name in enumerate(action_classes)}
        with open(seqmap_path, "r", encoding="utf-8") as f:
            sequence_names = [line.strip() for line in f.readlines() if line.strip()]
        for sequence_name in sequence_names:
            action_item = sequence_actions.get(sequence_name)
            if isinstance(action_item, dict):
                for action_name in action_item.values():
                    if action_name in class_to_idx and class_to_idx[action_name] < num_classes:
                        counts[class_to_idx[action_name]] += 1
            elif action_item in class_to_idx and class_to_idx[action_item] < num_classes:
                counts[class_to_idx[action_item]] += 1

    if counts.sum() == 0:
        if logger is not None:
            logger.warning("ACTION_FOCAL_ALPHA=auto requested, but no sequence action labels were found.")
        return None

    beta = float(config.get("ACTION_CLASS_BALANCE_BETA", 0.999))
    effective_num = 1.0 - torch.pow(torch.tensor(beta, dtype=torch.float32), counts.clamp(min=1.0))
    weights = (1.0 - beta) / effective_num
    weights = weights / weights.mean().clamp(min=1e-6)
    max_weight = config.get("ACTION_CLASS_MAX_WEIGHT", None)
    if max_weight is not None:
        weights = weights.clamp(max=float(max_weight))
        weights = weights / weights.mean().clamp(min=1e-6)
    alpha = [float(v) for v in weights.tolist()]
    if logger is not None:
        logger.info(
            log=f"ACTION_FOCAL_ALPHA=auto from {action_source} action labels. "
                f"counts={counts.to(torch.int64).tolist()}, alpha={alpha}"
        )
    return alpha


def build_track_action_targets(annotations: list, action_logits: torch.Tensor, device):
    """Build [B, N] per-track action targets aligned with action logits."""
    batch_size = len(annotations)
    clip_len = len(annotations[0])
    num_tracks = action_logits.shape[1]
    action_labels_all = []
    action_masks_all = []
    for b in range(batch_size):
        padded_actions = torch.full((num_tracks,), -1, dtype=torch.int64, device=device)
        padded_masks = torch.zeros(num_tracks, dtype=torch.bool, device=device)

        # Use trajectory_ann_idxs to recover original annotation IDs/actions.
        # trajectory_id_labels are randomly remapped IDDecoder labels, not raw bird IDs.
        traj_ann_idxs = torch.cat(
            [annotations[b][t]["trajectory_ann_idxs"][0, 0, :] for t in range(clip_len)],
            dim=0,
        ).reshape(clip_len, -1)
        traj_masks = torch.cat(
            [annotations[b][t]["trajectory_id_masks"][0, 0, :] for t in range(clip_len)],
            dim=0,
        ).reshape(clip_len, -1)

        for n in range(min(traj_ann_idxs.shape[1], num_tracks)):
            action_votes = []
            for t in range(clip_len):
                if traj_masks[t, n]:
                    continue
                ann_idx = int(traj_ann_idxs[t, n].item())
                if ann_idx < 0 or ann_idx >= len(annotations[b][t]["id"]):
                    continue
                action_tensor = annotations[b][t].get("action", None)
                if action_tensor is None:
                    continue
                action_idx = int(action_tensor[ann_idx].item())
                if action_idx >= 0:
                    action_votes.append(action_idx)
            if action_votes:
                padded_actions[n] = max(set(action_votes), key=action_votes.count)
                padded_masks[n] = True

        action_labels_all.append(padded_actions)
        action_masks_all.append(padded_masks)

    return torch.stack(action_labels_all), torch.stack(action_masks_all)


def train_one_epoch(
        # Infos:
        accelerator: Accelerator,
        logger: Logger,
        states: dict,
        epoch: int,
        dataloader: DataLoader,
        model,
        detr_criterion,
        id_criterion,
        reid_criterion,
        optimizer,
        scheduler,
        only_detr,
        lr_warmup_epochs: int,
        lr_warmup_tgt_lr: float,
        detr_num_train_frames: int,
        detr_num_checkpoint_frames: int,
        detr_criterion_batch_len: int,
        use_decoder_checkpoint: bool,
        accumulate_steps: int = 1,
        separate_clip_norm: bool = True,
        max_clip_norm: float = 0.1,
        use_accelerate_clip_norm: bool = True,
        logging_interval: int = 20,
        save_checkpoint_per_steps: int = 0,
        max_steps_per_epoch: int | None = None,
        # For multi last checkpoints:
        outputs_dir: str = None,
        is_last_epochs: bool = False,
        multi_last_checkpoints: int = 0,
        # Action classification params:
        action_loss_weight: float = 0.0,
        video_action_loss_weight: float = 0.0,
        action_focal_alpha=None,
        action_focal_gamma: float = 2.0,
        reid_loss_weight: float = 1.0,
        video_action_head_only: bool = False,
        action_head_only: bool = False,
):
    current_last_checkpoint_idx = 0

    model.train()
    tps = TPS()     # time per step
    metrics = Metrics()
    optimizer.zero_grad()
    step_timestamp = tps.timestamp()
    device = accelerator.device
    _B = dataloader.batch_sampler.batch_size
    _num_gts_per_frame = 0

    # Prepare for gradient clip norm:
    model_without_ddp = get_model(model)
    if video_action_head_only or action_head_only:
        model_without_ddp.eval()
        if video_action_head_only:
            model_without_ddp.video_action_head.train()
        if action_head_only:
            model_without_ddp.action_head.train()
    detr_params = []
    other_params = []
    for name, param in model_without_ddp.named_parameters():
        if not param.requires_grad:
            continue
        if "detr" in name:
            detr_params.append(param)
        else:
            other_params.append(param)

    # Prepare action classification alpha weights tensor (if enabled):
    _action_alpha_tensor = None
    if action_focal_alpha is not None:
        _action_alpha_tensor = torch.tensor(action_focal_alpha, dtype=torch.float32)

    for step, samples in enumerate(dataloader):
        states["epoch"] = epoch
        states["epoch_step"] = step
        if max_steps_per_epoch is not None and step >= max_steps_per_epoch:
            logger.info(log=f"Reached MAX_STEPS_PER_EPOCH={max_steps_per_epoch}; ending epoch {epoch} early.")
            break
        images, annotations, metas = samples["images"], samples["annotations"], samples["metas"]
        # Normalize the images:
        # (Normally, it should be done in the dataloader, but here we do it in the training loop (on cuda).)
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        images.tensors = v2.functional.to_dtype(images.tensors, dtype=torch.float32, scale=True)
        images.tensors = v2.functional.normalize(images.tensors, mean=mean, std=std)
        # A hack implementation to recover 0.0 in the masked regions:
        images.tensors = images.tensors * (~images.mask[:, :, None, ...]).to(torch.float32)
        images.tensors = images.tensors.contiguous()

        # Learning rate warmup:
        if epoch < lr_warmup_epochs:
            # Do warmup:
            lr_warmup(
                optimizer=optimizer,
                epoch=epoch, curr_iter=step, tgt_lr=lr_warmup_tgt_lr,
                warmup_epochs=lr_warmup_epochs, num_iter_per_epoch=len(dataloader),
            )

        _B, _T = len(annotations), len(annotations[0])
        detr_num_train_frames = min(detr_num_train_frames, _T)

        # Prepare the DETR targets from the annotations:
        detr_targets_flatten = annotations_to_flatten_detr_targets(annotations=annotations, device=device)

        # Select the training and no_grad frames:
        random_frame_idxs = torch.randperm(_T, device=device)   # use these random indices to select the frames.
        go_back_frame_idxs = torch.argsort(random_frame_idxs)   # use these indices to go back to the original order.
        go_back_frame_idxs_flatten = torch.cat([
            go_back_frame_idxs + _T * b for b in range(_B)
        ])      # only used for the DETR's criterion.
        # Split random_frame_idxs into training and no_grad frame indices:
        detr_train_frame_idxs = random_frame_idxs[:detr_num_train_frames]
        detr_no_grad_frame_idxs = random_frame_idxs[detr_num_train_frames:]

        detr_outputs_flatten_idxs = torch.arange(_B * _T, device=device)
        detr_outputs_flatten_idxs = einops.rearrange(detr_outputs_flatten_idxs, "(b t) -> b t", b=_B)
        detr_outputs_flatten_idxs = torch.cat([
            einops.rearrange(detr_outputs_flatten_idxs[:, :detr_num_train_frames], "b t -> (b t)"),
            einops.rearrange(detr_outputs_flatten_idxs[:, detr_num_train_frames:], "b t -> (b t)"),
        ], dim=0)
        detr_outputs_flatten_go_back_idxs = torch.argsort(detr_outputs_flatten_idxs)
        pass
        # Select the training and no_grad frames:
        detr_train_frames = nested_tensor_index_select(images, dim=1, index=detr_train_frame_idxs)
        detr_no_grad_frames = nested_tensor_index_select(images, dim=1, index=detr_no_grad_frame_idxs)

        # Prepare for the DETR forward function, turn the (B, T, ...) images to (B*T, ...) (or said flatten):
        detr_train_frames.tensors = einops.rearrange(detr_train_frames.tensors, "b t c h w -> (b t) c h w").contiguous()
        detr_train_frames.mask = einops.rearrange(detr_train_frames.mask, "b t h w -> (b t) h w").contiguous()
        detr_no_grad_frames.tensors = einops.rearrange(detr_no_grad_frames.tensors, "b t c h w -> (b t) c h w").contiguous()
        detr_no_grad_frames.mask = einops.rearrange(detr_no_grad_frames.mask, "b t h w -> (b t) h w").contiguous()

        # TODO: For DeNoise (e.g., in DINO-DETR),
        #       need to split the detr_targets_flatten into training and no_grad parts.

        # DETR forward:
        # 1. no_grad frames:
        if _T > detr_num_train_frames:      # do have no_grad frames (if not, skip this part)
            with torch.no_grad():
                if detr_num_checkpoint_frames == 0 or detr_num_checkpoint_frames * 4 >= len(detr_no_grad_frames):
                    # Directly forward the no_grad frames:
                    detr_no_grad_outputs = model(frames=detr_no_grad_frames, part="detr")
                else:
                    # Split the no_grad frames into batched iterations (reduce the memory usage):
                    detr_no_grad_outputs = None
                    for batch_samples in batch_iterator(
                        detr_num_checkpoint_frames * 4,
                        detr_no_grad_frames,
                    ):
                        batch_frames = batch_samples[0]
                        _ = model(frames=batch_frames, part="detr")
                        detr_no_grad_outputs = tensor_dict_cat(detr_no_grad_outputs, _, dim=0)
        else:                               # no no_grad frames
            detr_no_grad_outputs = None

        # 2. training frames:
        if detr_num_train_frames > 0:
            if detr_num_checkpoint_frames == 0 or detr_num_checkpoint_frames >= len(detr_train_frames):
                # Directly forward the training frames:
                detr_train_outputs = model(frames=detr_train_frames, part="detr")
            else:
                # Split the training frames into batched iterations (reduce the memory usage):
                detr_train_outputs = None
                for batch_samples in batch_iterator(
                    detr_num_checkpoint_frames,
                    detr_train_frames,
                ):
                    batch_frames = batch_samples[0]
                    _ = model(frames=batch_frames, part="detr", use_checkpoint=True)
                    detr_train_outputs = tensor_dict_cat(detr_train_outputs, _, dim=0)
        else:
            detr_train_outputs = None

        # Combine training and no_grad outputs:
        detr_outputs = tensor_dict_cat(detr_train_outputs, detr_no_grad_outputs, dim=0)
        # Recover the order of the outputs:
        detr_outputs = tensor_dict_index_select(detr_outputs, index=detr_outputs_flatten_go_back_idxs, dim=0)
        detr_outputs = tensor_dict_index_select(detr_outputs, index=go_back_frame_idxs_flatten, dim=0)

        # DETR criterion:
        detr_loss_dict, detr_indices = detr_criterion(outputs=detr_outputs, targets=detr_targets_flatten, batch_len=detr_criterion_batch_len)

        # Whether to only train the DETR, OR to train the MOT-bird together:
        if not only_detr:
            _G, _, _N = annotations[0][0]["trajectory_id_labels"].shape
            # Need to prepare for MOT-bird:
            seq_info = prepare_for_mot_bird(
                detr_outputs=detr_outputs, annotations=annotations, detr_indices=detr_indices,
            )
            seq_info = model(seq_info=seq_info, part="trajectory_modeling")
            if video_action_head_only or action_head_only:
                id_loss = None
                reid_loss_dict = None
                reid_loss = None
            else:
                id_logits, id_gts, id_masks = model(
                    seq_info=seq_info,
                    part="id_decoder",
                    use_decoder_checkpoint=use_decoder_checkpoint,
                )
                id_loss = id_criterion(id_logits=id_logits, id_labels=id_gts, id_masks=id_masks)
                _num_gts_per_frame = max(_num_gts_per_frame, id_gts.shape[-1])

                if reid_criterion is not None:
                    reid_outputs = model(seq_info=seq_info, part="reid")
                    reid_loss_dict = reid_criterion(reid_outputs=reid_outputs, seq_info=seq_info)
                    reid_loss = reid_loss_dict["loss_reid"] * reid_loss_weight
                else:
                    reid_loss_dict = None
                    reid_loss = None

            # Action classification (if enabled):
            if hasattr(model_without_ddp, 'action_head') and model_without_ddp.action_head is not None:
                action_logits = model(seq_info=seq_info, part="action")  # [B, N, num_actions]
                action_labels, action_masks = build_track_action_targets(
                    annotations=annotations,
                    action_logits=action_logits,
                    device=device,
                )
                
                valid = action_masks & (action_labels >= 0)
                if valid.any():
                    action_logits_flat = action_logits[valid]
                    action_labels_flat = action_labels[valid]
                    # Focal Loss: FL(p_t) = -alpha_t * (1 - p_t)^gamma * CE
                    ce_loss = torch.nn.functional.cross_entropy(action_logits_flat, action_labels_flat, reduction='none')
                    pt = torch.exp(-ce_loss)
                    focal_loss = ((1 - pt) ** action_focal_gamma) * ce_loss
                    if _action_alpha_tensor is not None:
                        alpha_t = _action_alpha_tensor.to(device)[action_labels_flat]
                        focal_loss = alpha_t * focal_loss
                    action_loss_raw = focal_loss.mean()
                    action_loss = action_loss_raw * action_loss_weight
                    metrics.update(name="action_loss", value=action_loss_raw.item())
                    metrics.update(name="action_acc", value=(action_logits_flat.argmax(dim=-1) == action_labels_flat).float().mean().item())
                else:
                    action_loss = torch.tensor(0.0, device=device)
            else:
                action_loss = None

            # Video-level action classification from sequence_actions.json (if enabled):
            if hasattr(model_without_ddp, 'video_action_head') and model_without_ddp.video_action_head is not None:
                video_action_logits = model(seq_info=seq_info, part="video_action")
                video_action_labels = torch.tensor(
                    [metas[b][0].get("action_label", -1) for b in range(_B)],
                    dtype=torch.int64,
                    device=device,
                )
                video_valid = video_action_labels >= 0
                if video_valid.any():
                    video_logits_valid = video_action_logits[video_valid]
                    video_labels_valid = video_action_labels[video_valid]
                    video_ce_loss = torch.nn.functional.cross_entropy(
                        video_logits_valid,
                        video_labels_valid,
                        reduction='none',
                    )
                    video_pt = torch.exp(-video_ce_loss)
                    video_focal_loss = ((1 - video_pt) ** action_focal_gamma) * video_ce_loss
                    if _action_alpha_tensor is not None:
                        alpha_t = _action_alpha_tensor.to(device)[video_labels_valid]
                        video_focal_loss = alpha_t * video_focal_loss
                    video_action_loss_raw = video_focal_loss.mean()
                    video_action_loss = video_action_loss_raw * video_action_loss_weight
                    video_probs = video_logits_valid.softmax(dim=-1)
                    video_conf, video_pred = video_probs.max(dim=-1)
                    metrics.update(name="video_action_loss", value=video_action_loss_raw.item())
                    metrics.update(name="video_action_acc", value=(video_pred == video_labels_valid).float().mean().item())
                    metrics.update(name="video_action_confidence", value=video_conf.mean().item())
                else:
                    video_action_loss = torch.tensor(0.0, device=device)
            else:
                video_action_loss = None
        else:
            id_loss = None
            action_loss = None
            video_action_loss = None
            reid_loss = None
            reid_loss_dict = None

        # Backward:
        with accelerator.autocast():
            detr_weight_dict = detr_criterion.weight_dict
            detr_loss = sum(
                detr_loss_dict[k] * detr_weight_dict[k] for k in detr_loss_dict.keys() if k in detr_weight_dict
            )
            train_detr_loss = 0 if (video_action_head_only or action_head_only) else detr_loss
            loss = (
                train_detr_loss
                + (id_loss if id_loss is not None else 0) * id_criterion.weight
                + (reid_loss if reid_loss is not None else 0)
                + (action_loss if action_loss is not None else 0)
                + (video_action_loss if video_action_loss is not None else 0)
            )
            # Logging losses:
            metrics.update(name="loss", value=loss.item())
            metrics.update(name="detr_loss", value=detr_loss.item())
            if id_loss is not None:
                metrics.update(name="id_loss", value=id_loss.item())
            if reid_loss_dict is not None:
                metrics.update(name="reid_loss", value=reid_loss_dict["loss_reid"].item())
                metrics.update(name="reid_ce_loss", value=reid_loss_dict["loss_reid_ce"].item())
                metrics.update(name="reid_supcon_loss", value=reid_loss_dict["loss_reid_supcon"].item())
                metrics.update(name="reid_valid_samples", value=float(reid_loss_dict["reid_valid_samples"]))
            for k, v in detr_loss_dict.items():
                metrics.update(name=k, value=v.item())
            loss /= accumulate_steps
            accelerator.backward(loss)  # use this line to replace loss.backward()
            if (step + 1) % accumulate_steps == 0:
                if use_accelerate_clip_norm:
                    # Fix: unscale once before clipping, since both param groups share the same optimizer
                    # accelerator.clip_grad_norm_ calls scaler.unscale_() internally,
                    # calling it twice on the same optimizer causes RuntimeError
                    accelerator.unscale_gradients()
                    if separate_clip_norm:
                        detr_grad_norm = torch.nn.utils.clip_grad_norm_(detr_params, max_clip_norm) if detr_params else torch.tensor(0.0, device=device)
                        other_grad_norm = torch.nn.utils.clip_grad_norm_(other_params, max_clip_norm) if other_params else torch.tensor(0.0, device=device)
                    else:
                        detr_grad_norm = other_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_clip_norm)
                else:
                    if separate_clip_norm:
                        accelerator.unscale_gradients()
                        detr_grad_norm = torch.nn.utils.clip_grad_norm_(detr_params, max_clip_norm) if detr_params else torch.tensor(0.0, device=device)
                        other_grad_norm = torch.nn.utils.clip_grad_norm_(other_params, max_clip_norm) if other_params else torch.tensor(0.0, device=device)
                    else:
                        accelerator.unscale_gradients()
                        detr_grad_norm = other_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_clip_norm)
                # Hack implementation to log grad_norm
                metrics.update(name="detr_grad_norm", value=detr_grad_norm.item())
                metrics.update(name="other_grad_norm", value=other_grad_norm.item())
                optimizer.step()
                optimizer.zero_grad()

        # Logging:
        tps.update(tps=tps.timestamp() - step_timestamp)
        step_timestamp = tps.timestamp()
        # Logging:
        if step % logging_interval == 0:
            # logger.info(f"[Epoch: {epoch}] [{step}/{total_steps}] [tps: {tps.average:.2f}s]")
            # Get learning rate for current step:
            _lr = optimizer.state_dict()["param_groups"][-1]["lr"]
            # Get the GPU memory usage:
            torch.cuda.synchronize()
            _cuda_memory = torch.cuda.max_memory_allocated(device) / 1024 / 1024
            _cuda_memory = torch.tensor([_cuda_memory], device=device)
            # _cuda_memory_reduce = accelerator.reduce(_cuda_memory, reduction="none")
            _gathered_cuda_memory = accelerator.gather(_cuda_memory)
            _max_cuda_memory = _gathered_cuda_memory.max().item()
            accelerator.wait_for_everyone()
            # Clear some values:
            metrics["lr"].clear()  # clear the learning rate value from last step
            metrics["max_cuda_mem(MB)"].clear()
            # Update them to the metrics:
            metrics.update(name="lr", value=_lr)
            metrics.update(name="max_cuda_mem(MB)", value=_max_cuda_memory)
            # Sync the metrics:
            metrics.sync()
            eta = tps.eta(total_steps=len(dataloader), current_steps=step)
            logger.metrics(
                log=f"[Epoch: {epoch}] [{step}/{len(dataloader)}] "
                    f"[tps: {tps.average:.2f}s] [eta: {TPS.format(eta)}] ",
                metrics=metrics,
                global_step=states["global_step"],
            )
        # For multi last checkpoints:
        if is_last_epochs and multi_last_checkpoints > 0:
            if (step + 1) == int(math.ceil((len(dataloader) / multi_last_checkpoints) * (current_last_checkpoint_idx + 1))):
                _dir = os.path.join(outputs_dir, "multi_last_checkpoints")
                os.makedirs(_dir, exist_ok=True)
                save_checkpoint(
                    model=model,
                    path=os.path.join(_dir, f"last_checkpoint_{current_last_checkpoint_idx}.pth"),
                    states=states,
                    optimizer=None,
                    scheduler=None,
                    only_detr=only_detr,
                )
                logger.info(
                    log=f"Save the last checkpoint {current_last_checkpoint_idx} at step {step}."
                )
                current_last_checkpoint_idx += 1
        if save_checkpoint_per_steps and (step + 1) % save_checkpoint_per_steps == 0:
            latest_path = os.path.join(outputs_dir, "checkpoint_latest.pth")
            save_checkpoint(
                model=model,
                path=latest_path,
                states=states,
                optimizer=optimizer,
                scheduler=scheduler,
                only_detr=only_detr,
            )
            logger.info(log=f"Saved latest checkpoint at epoch {epoch}, step {step}: {latest_path}")
        # Update the counters:
        states["epoch_step"] = step + 1
        states["global_step"] += 1
    return metrics


def get_param_groups(model, config) -> list[dict]:
    def _match_names(_name, _key_names):
        for _k in _key_names:
            if _k in _name:
                return True
        return False

    # Keywords:
    backbone_names = config["LR_BACKBONE_NAMES"]
    linear_proj_names = config["LR_LINEAR_PROJ_NAMES"]
    dictionary_names = config["LR_DICTIONARY_NAMES"]
    pass
    # Param groups:
    param_groups = [
        {
            "params": [p for n, p in model.named_parameters() if _match_names(n, backbone_names) and p.requires_grad],
            "lr_scale": config["LR_BACKBONE_SCALE"],
            "lr": config["LR"] * config["LR_BACKBONE_SCALE"]
        },
        {
            "params": [p for n, p in model.named_parameters() if _match_names(n, linear_proj_names) and p.requires_grad],
            "lr_scale": config["LR_LINEAR_PROJ_SCALE"],
            "lr": config["LR"] * config["LR_LINEAR_PROJ_SCALE"]
        },
        {
            "params": [p for n, p in model.named_parameters() if _match_names(n, dictionary_names) and p.requires_grad],
            "lr_scale": config["LR_DICTIONARY_SCALE"],
            "lr": config["LR"] * config["LR_DICTIONARY_SCALE"]
        },
        {
            "params": [p for n, p in model.named_parameters()
                       if not _match_names(n, backbone_names)
                       and not _match_names(n, linear_proj_names)
                       and not _match_names(n, dictionary_names)
                       and p.requires_grad],
        }
    ]
    return param_groups


def lr_warmup(optimizer, epoch: int, curr_iter: int, tgt_lr: float, warmup_epochs: int, num_iter_per_epoch: int):
    # min_lr = 1e-8
    total_warmup_iters = warmup_epochs * num_iter_per_epoch
    current_lr_ratio = (epoch * num_iter_per_epoch + curr_iter + 1) / total_warmup_iters
    current_lr = tgt_lr * current_lr_ratio
    for param_grop in optimizer.param_groups:
        if "lr_scale" in param_grop:
            param_grop["lr"] = current_lr * param_grop["lr_scale"]
        else:
            param_grop["lr"] = current_lr
        pass
    return


def annotations_to_flatten_detr_targets(annotations: list, device):
    """
    Args:
        annotations: annotations from the dataloader.
        device: move the targets to the device.

    Returns:
        A list of targets for the DETR model supervision, len=(B*T).
    """
    targets = []
    for annotation in annotations:      # scan by batch
        for ann in annotation:          # scan by frame
            targets.append(
                {
                    "boxes": ann["bbox"].to(device),
                    "labels": ann["category"].to(device),
                }
            )
    return targets


def nested_tensor_index_select(nested_tensor: NestedTensor, dim: int, index: torch.Tensor):
    tensors, mask = nested_tensor.decompose()
    _device = tensors.device
    index = index.to(_device)
    selected_tensors = torch.index_select(input=tensors, dim=dim, index=index).contiguous()
    selected_mask = torch.index_select(input=mask, dim=dim, index=index).contiguous()
    return NestedTensor(tensors=selected_tensors, mask=selected_mask)


def batch_iterator(batch_size: int, *args) -> Generator[List[Any], None, None]:
    assert len(args) > 0 and all(
        len(a) == len(args[0]) for a in args
    ), "Batched iteration must have inputs of all the same size."
    n_batches = len(args[0]) // batch_size + int(len(args[0]) % batch_size != 0)
    for b in range(n_batches):
        yield [arg[b * batch_size: (b + 1) * batch_size] for arg in args]


def tensor_dict_cat(tensor_dict1, tensor_dict2, dim=0):
    if tensor_dict1 is None or tensor_dict2 is None:
        assert tensor_dict1 is not None or tensor_dict2 is not None, "One of the tensor dict should be not None."
        return tensor_dict1 if tensor_dict2 is None else tensor_dict2
    else:
        res_tensor_dict = defaultdict()
        for k in tensor_dict1.keys():
            if isinstance(tensor_dict1[k], torch.Tensor):
                res_tensor_dict[k] = torch.cat([tensor_dict1[k], tensor_dict2[k]], dim=dim)
            elif isinstance(tensor_dict1[k], dict):
                res_tensor_dict[k] = tensor_dict_cat(tensor_dict1[k], tensor_dict2[k], dim=dim)
            elif isinstance(tensor_dict1[k], list):
                assert len(tensor_dict1[k]) == len(tensor_dict2[k]), "The list should have the same length."
                res_tensor_dict[k] = [
                    tensor_dict_cat(tensor_dict1[k][_], tensor_dict2[k][_], dim=dim)
                    for _ in range(len(tensor_dict1[k]))
                ]
            else:
                raise ValueError(f"Unsupported type {type(tensor_dict1[k])} in the tensor dict concat.")
        return dict(res_tensor_dict)


def tensor_dict_index_select(tensor_dict, index, dim=0):
    res_tensor_dict = defaultdict()
    for k in tensor_dict.keys():
        if isinstance(tensor_dict[k], torch.Tensor):
            res_tensor_dict[k] = torch.index_select(tensor_dict[k], index=index, dim=dim).contiguous()
        elif isinstance(tensor_dict[k], dict):
            res_tensor_dict[k] = tensor_dict_index_select(tensor_dict[k], index=index, dim=dim)
        elif isinstance(tensor_dict[k], list):
            res_tensor_dict[k] = [
                tensor_dict_index_select(tensor_dict[k][_], index=index, dim=dim)
                for _ in range(len(tensor_dict[k]))
            ]
        else:
            raise ValueError(f"Unsupported type {type(tensor_dict[k])} in the tensor dict index select.")
    return dict(res_tensor_dict)


def prepare_for_mot_bird(detr_outputs, annotations, detr_indices):
    _B, _T = len(annotations), len(annotations[0])
    _G, _, _N = annotations[0][0]["trajectory_id_labels"].shape
    _device = detr_outputs["pred_logits"].device
    _feature_dim = detr_outputs["outputs"].shape[-1]
    # Init corresponding variables:
    trajectory_id_labels = - torch.ones((_B, _G, _T, _N), dtype=torch.int64, device=_device)
    trajectory_times = - torch.ones((_B, _G, _T, _N), dtype=torch.int64, device=_device)
    trajectory_masks = torch.ones((_B, _G, _T, _N), dtype=torch.bool, device=_device)
    trajectory_boxes = torch.zeros((_B, _G, _T, _N, 4), dtype=torch.float32, device=_device)
    trajectory_features = torch.zeros((_B, _G, _T, _N, _feature_dim), dtype=torch.float32, device=_device)
    unknown_id_labels = - torch.ones((_B, _G, _T, _N), dtype=torch.int64, device=_device)
    unknown_times = - torch.ones((_B, _G, _T, _N), dtype=torch.int64, device=_device)
    unknown_masks = torch.ones((_B, _G, _T, _N), dtype=torch.bool, device=_device)
    unknown_boxes = torch.zeros((_B, _G, _T, _N, 4), dtype=torch.float32, device=_device)
    unknown_features = torch.zeros((_B, _G, _T, _N, _feature_dim), dtype=torch.float32, device=_device)
    for b in range(_B):
        for t in range(_T):
            flatten_idx = b * _T + t
            go_back_detr_idxs = torch.argsort(detr_indices[flatten_idx][1])
            detr_output_embeds = detr_outputs["outputs"][flatten_idx][detr_indices[flatten_idx][0][go_back_detr_idxs]]
            detr_boxes = detr_outputs["pred_boxes"][flatten_idx][detr_indices[flatten_idx][0][go_back_detr_idxs]]
            # detr_output_embeds = einops.repeat(detr_output_embeds, "n d -> g n d", g=_G)
            # detr_boxes = einops.repeat(detr_boxes, "n d -> g n d", g=_G)
            for group in range(_G):
                _curr_traj_ann_idxs = annotations[b][t]["trajectory_ann_idxs"][group, 0, :]
                _curr_unk_ann_idxs = annotations[b][t]["unknown_ann_idxs"][group, 0, :]
                _curr_traj_masks = annotations[b][t]["trajectory_id_masks"][group, 0, :]
                _curr_unk_masks = annotations[b][t]["unknown_id_masks"][group, 0, :]
                # Fill the fields:
                trajectory_id_labels[b, group, t] = annotations[b][t]["trajectory_id_labels"][group, 0, :]
                unknown_id_labels[b, group, t] = annotations[b][t]["unknown_id_labels"][group, 0, :]
                trajectory_times[b, group, t] = annotations[b][t]["trajectory_times"][group, 0, :]
                unknown_times[b, group, t] = annotations[b][t]["unknown_times"][group, 0, :]
                trajectory_masks[b, group, t] = _curr_traj_masks
                unknown_masks[b, group, t] = _curr_unk_masks
                trajectory_features[b, group, t, ~_curr_traj_masks] = detr_output_embeds[_curr_traj_ann_idxs[~_curr_traj_masks]]
                unknown_features[b, group, t, ~_curr_unk_masks] = detr_output_embeds[_curr_unk_ann_idxs[~_curr_unk_masks]]
                trajectory_boxes[b, group, t, ~_curr_traj_masks] = detr_boxes[_curr_traj_ann_idxs[~_curr_traj_masks]]
                unknown_boxes[b, group, t, ~_curr_unk_masks] = detr_boxes[_curr_unk_ann_idxs[~_curr_unk_masks]]
                pass
            pass
    return {
        "trajectory_id_labels": trajectory_id_labels,
        "trajectory_times": trajectory_times,
        "trajectory_masks": trajectory_masks,
        "trajectory_boxes": trajectory_boxes,
        "trajectory_features": trajectory_features,
        "unknown_id_labels": unknown_id_labels,
        "unknown_times": unknown_times,
        "unknown_masks": unknown_masks,
        "unknown_boxes": unknown_boxes,
        "unknown_features": unknown_features,
    }


if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # from issue: https://github.com/pytorch/pytorch/issues/11201
    # import torch.multiprocessing
    # torch.multiprocessing.set_sharing_strategy('file_system')

    # Get runtime option:
    opt = runtime_option()
    cfg = yaml_to_dict(opt.config_path)

    # Loading super config:
    if opt.super_config_path is not None:   # the runtime option is priority
        cfg = load_super_config(cfg, opt.super_config_path)
    else:                                   # if not, use the default super config path in the config file
        cfg = load_super_config(cfg, cfg["SUPER_CONFIG_PATH"])

    # Combine the config and runtime into config dict:
    cfg = update_config(config=cfg, option=opt)

    # Call the "train_engine" function:
    if cfg["EXP_NAME"] is None:
        cfg["EXP_NAME"] = os.path.splitext(os.path.basename(opt.config_path))[0]
    outputs_dir = cfg["OUTPUTS_DIR"] if cfg["OUTPUTS_DIR"] is not None else os.path.join("./outputs/", cfg["EXP_NAME"])
    train_engine(config=cfg)

    # Auto-generate training plots after training:
    _train_log_dir = os.path.join(outputs_dir if outputs_dir else f"./outputs/{cfg['EXP_NAME']}", "train")
    if os.path.isfile(os.path.join(_train_log_dir, "log.txt")):
        try:
            from plot_metrics import parse_log, make_plots
            _metrics = parse_log(os.path.join(_train_log_dir, "log.txt"))
            if len(_metrics["step"]) > 0:
                make_plots(_metrics, _train_log_dir)
                print(f"[PLOT] Training plots saved to {_train_log_dir}")
        except Exception as _e:
            print(f"[WARNING] Failed to generate training plots: {_e}")

    run_post_training_eval(config=cfg, outputs_dir=outputs_dir)

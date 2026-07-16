import gc
import os
import time
import torch
from accelerate import Accelerator
from accelerate.state import PartialState
from torch.utils.data import DataLoader

from runtime_option import runtime_option
from utils.misc import yaml_to_dict
from configs.util import load_super_config, update_config
from log.logger import Logger
from data.joint_dataset import dataset_classes, resolve_dataset_class
from data.seq_dataset import SeqDataset
from models.runtime_tracker import RuntimeTracker
from models.mot_bird import build as build_mot_bird
from models.misc import load_checkpoint


def submit_and_evaluate(config: dict):
    # Init Accelerator at beginning:
    accelerator = Accelerator()
    state = PartialState()

    mode = config.get("INFERENCE_MODE", "submit")
    # Only support submit mode for blind review
    mode = "submit"
    # Generate the output dir:
    assert "OUTPUTS_DIR" in config and config["OUTPUTS_DIR"] is not None, "OUTPUTS_DIR is not set."
    outputs_dir = config["OUTPUTS_DIR"]
    inference_group = config["INFERENCE_GROUP"]
    inference_dataset = config["INFERENCE_DATASET"]
    inference_split = config["INFERENCE_SPLIT"]
    inference_model = config["INFERENCE_MODEL"]
    _inference_model_name = os.path.split(inference_model)[-1][:-4]
    outputs_dir = os.path.join(
        outputs_dir, mode, inference_group, inference_dataset, inference_split, _inference_model_name
    )
    _is_outputs_dir_exist = os.path.exists(outputs_dir)
    accelerator.wait_for_everyone()
    os.makedirs(outputs_dir, exist_ok=True)

    # Init Logger, do not use wandb:
    logger = Logger(
        logdir=str(outputs_dir),
        use_wandb=False,
        config=config,
        # exp_owner=config["EXP_OWNER"],
        # exp_project=config["EXP_PROJECT"],
        # exp_group=config["EXP_GROUP"],
        # exp_name=config["EXP_NAME"],
    )
    # Log runtime config:
    logger.config(config=config)
    # Log other infos:
    logger.info(
        f"{mode.capitalize()} model: {inference_model}, inference dataset: {inference_dataset}, "
        f"inference split: {inference_split}, inference group: {inference_group}."
    )
    if _is_outputs_dir_exist:
        logger.warning(f"Outputs dir '{outputs_dir}' already exists, may overwrite the existing files.")
        time.sleep(5)   # wait for 5 seconds, give the user a chance to cancel.
    else:
        logger.info(f"Outputs dir '{outputs_dir}' created.")

    model, _ = build_mot_bird(config=config)

    use_previous_checkpoint = config.get("USE_PREVIOUS_CHECKPOINT", False)
    if not use_previous_checkpoint:
        load_checkpoint(model, path=config["INFERENCE_MODEL"])
    else:
        from models.misc import load_previous_checkpoint
        load_previous_checkpoint(model, path=config["INFERENCE_MODEL"])

    model = accelerator.prepare(model)

    submit_and_evaluate_one_model(
        accelerator=accelerator,
        state=state,
        logger=logger,
        model=model,
        data_root=config["DATA_ROOT"],
        dataset=config["INFERENCE_DATASET"],
        data_split=config["INFERENCE_SPLIT"],
        outputs_dir=outputs_dir,
        image_max_longer=config["INFERENCE_MAX_LONGER"],
        size_divisibility=config.get("SIZE_DIVISIBILITY", 0),
        use_sigmoid=config.get("USE_FOCAL_LOSS", False),
        assignment_protocol=config.get("ASSIGNMENT_PROTOCOL", "hungarian"),
        miss_tolerance=config["MISS_TOLERANCE"],
        det_thresh=config["DET_THRESH"],
        newborn_thresh=config["NEWBORN_THRESH"],
        id_thresh=config["ID_THRESH"],
        area_thresh=config.get("AREA_THRESH", 0),
        inference_only_detr=config["INFERENCE_ONLY_DETR"] if config["INFERENCE_ONLY_DETR"] is not None
        else config["ONLY_DETR"],
        dtype=config.get("INFERENCE_DTYPE", "FP32"),
        skip_existing_tracker=config.get("SKIP_EXISTING_TRACKER", False),
        use_association_fusion=config.get("USE_ASSOCIATION_FUSION", False),
        assoc_use_reid=config.get("ASSOC_USE_REID", True),
        assoc_use_motion=config.get("ASSOC_USE_MOTION", True),
        assoc_use_iou=config.get("ASSOC_USE_IOU", True),
        assoc_use_lost_memory=config.get("ASSOC_USE_LOST_MEMORY", True),
        assoc_id_weight=config.get("ASSOC_ID_WEIGHT", 1.0),
        assoc_reid_weight=config.get("ASSOC_REID_WEIGHT", 0.6),
        assoc_motion_weight=config.get("ASSOC_MOTION_WEIGHT", 0.5),
        assoc_iou_weight=config.get("ASSOC_IOU_WEIGHT", 0.2),
        assoc_motion_sigma=config.get("ASSOC_MOTION_SIGMA", 0.15),
        assoc_lost_thresh=config.get("ASSOC_LOST_THRESH", 0.45),
        assoc_lost_memory=config.get("ASSOC_LOST_MEMORY", 40),
        assoc_motion_ema=config.get("ASSOC_MOTION_EMA", 0.7),
    )
    return


def submit_and_evaluate_one_model(
        accelerator: Accelerator,
        state: PartialState,
        logger: Logger,
        model,
        data_root: str,
        dataset: str,
        data_split: str,
        # Outputs:
        outputs_dir: str,
        # Parameters with defaults:
        image_max_shorter: int = 800,
        image_max_longer: int = 1536,
        size_divisibility: int = 0,
        use_sigmoid: bool = False,
        assignment_protocol: str = "hungarian",
        miss_tolerance: int = 30,
        det_thresh: float = 0.5,
        newborn_thresh: float = 0.5,
        id_thresh: float = 0.1,
        area_thresh: int = 0,
        inference_only_detr: bool = False,
        dtype: str = "FP32",
        skip_existing_tracker: bool = False,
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
    # Build the datasets:
    dataset_class = resolve_dataset_class(data_root, dataset)
    inference_dataset = dataset_class(
        data_root=data_root,
        sub_dir=dataset,
        split=data_split,
        load_annotation=False,
    )
    # Set the dtype during inference:
    match dtype:
        case "FP32": dtype=torch.float32
        case "FP16": dtype=torch.float16
        case _: raise ValueError(f"Unknown dtype '{dtype}'.")
    # Filter out the sequences that will not be processed in this GPU (if we have multiple GPUs):
    _inference_sequence_names = list(inference_dataset.sequence_infos.keys())
    _inference_sequence_names.sort()
    # If we have multiple GPUs, we need to filter out the sequences that will not be processed in this GPU:
    # However, there is a special case that the number of GPUs is larger than the number of sequences:
    if len(_inference_sequence_names) <= state.process_index:
        logger.info(
            log=f"Number of sequences is smaller than the number of processes, "
                f"a fake sequence will be processed on process {state.process_index}.",
            only_main=False,
        )
        inference_dataset.sequence_infos = {
            _inference_sequence_names[0]: inference_dataset.sequence_infos[_inference_sequence_names[0]]
        }
        inference_dataset.image_paths = {
            _inference_sequence_names[0]: inference_dataset.image_paths[_inference_sequence_names[0]]
        }
        is_fake = True
    else:
        for _ in range(len(_inference_sequence_names)):
            if _ % state.num_processes != state.process_index:
                inference_dataset.sequence_infos.pop(_inference_sequence_names[_])
                inference_dataset.image_paths.pop(_inference_sequence_names[_])
        is_fake = False

    # Process each sequence:
    for sequence_name in inference_dataset.sequence_infos.keys():
        # break
        tracker_path = os.path.join(outputs_dir, "tracker", f"{sequence_name}.txt")
        if skip_existing_tracker and not is_fake and os.path.exists(tracker_path):
            logger.info(f"Skip existing tracker output for sequence {sequence_name}: {tracker_path}", only_main=False)
            continue

        sequence_dataset = SeqDataset(
            seq_info=inference_dataset.sequence_infos[sequence_name],
            image_paths=inference_dataset.image_paths[sequence_name],
            max_shorter=image_max_shorter,
            max_longer=image_max_longer,
            size_divisibility=size_divisibility,
            dtype=dtype,
        )
        sequence_loader = DataLoader(
            dataset=sequence_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            collate_fn=lambda x: x[0],
        )
        # sequence_loader = accelerator.prepare(sequence_loader)
        sequence_wh = sequence_dataset.seq_hw()
        runtime_tracker = RuntimeTracker(
            model=model,
            sequence_hw=sequence_wh,
            use_sigmoid=use_sigmoid,
            assignment_protocol=assignment_protocol,
            miss_tolerance=miss_tolerance,
            det_thresh=det_thresh,
            newborn_thresh=newborn_thresh,
            id_thresh=id_thresh,
            area_thresh=area_thresh,
            only_detr=inference_only_detr,
            dtype=dtype,
            use_association_fusion=use_association_fusion,
            assoc_use_reid=assoc_use_reid,
            assoc_use_motion=assoc_use_motion,
            assoc_use_iou=assoc_use_iou,
            assoc_use_lost_memory=assoc_use_lost_memory,
            assoc_id_weight=assoc_id_weight,
            assoc_reid_weight=assoc_reid_weight,
            assoc_motion_weight=assoc_motion_weight,
            assoc_iou_weight=assoc_iou_weight,
            assoc_motion_sigma=assoc_motion_sigma,
            assoc_lost_thresh=assoc_lost_thresh,
            assoc_lost_memory=assoc_lost_memory,
            assoc_motion_ema=assoc_motion_ema,
        )
        if is_fake:
            logger.info(
                f"Fake submitting sequence {sequence_name} with {len(sequence_loader)} frames.",
                only_main=False
            )
        else:
            logger.info(f"Submitting sequence {sequence_name} with {len(sequence_loader)} frames.", only_main=False)
        sequence_results, sequence_fps = get_results_of_one_sequence(
            runtime_tracker=runtime_tracker,
            sequence_loader=sequence_loader,
            logger=logger,
        )
        # Write the results to the submit file:
        if dataset in ["BFT", "BIRD_DARKLABEL"] or os.path.exists(os.path.join(data_root, dataset, f"{data_split}_seqmap.txt")):
            sequence_tracker_results = []
            for t in range(len(sequence_results)):
                for obj_id, score, category, bbox in zip(
                        sequence_results[t]["id"],
                        sequence_results[t]["score"],
                        sequence_results[t]["category"],
                        sequence_results[t]["bbox"],    # [x, y, w, h]
                ):
                    sequence_tracker_results.append(
                        f"{t + 1},{obj_id.item()},"
                        f"{bbox[0].item()},{bbox[1].item()},{bbox[2].item()},{bbox[3].item()},"
                        f"1,-1,-1,-1\n"
                    )
            if not is_fake:
                os.makedirs(os.path.join(outputs_dir, "tracker"), exist_ok=True)
                with open(tracker_path, "w") as submit_file:
                    submit_file.writelines(sequence_tracker_results)
                logger.success(f"Submit sequence {sequence_name} done, FPS: {sequence_fps:.2f}. "
                               f"Saved to {tracker_path}.",
                               only_main=False)
            else:
                logger.success(f"Fake submit sequence {sequence_name} done, FPS: {sequence_fps:.2f}.", only_main=False)
            pass
        else:
            raise NotImplementedError(f"Do not support to submit the results for dataset '{dataset}'.")

        del sequence_results, runtime_tracker, sequence_loader, sequence_dataset
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    accelerator.wait_for_everyone()
    logger.success(
        log=f"Submit done. Saved to {os.path.join(outputs_dir, 'tracker')}",
        only_main=True,
    )


@torch.no_grad()
def get_results_of_one_sequence(
        logger: Logger,
        runtime_tracker: RuntimeTracker,
        sequence_loader: DataLoader,
):
    tracker_results = []
    assert len(sequence_loader) > 10, "The sequence loader is too short."
    for t, (image, image_path) in enumerate(sequence_loader):
        if t == 10:
            begin_time = time.time()
        image.tensors = image.tensors.cuda()
        image.mask = image.mask.cuda()
        # image = nested_tensor_from_tensor_list(tensor_list=[image[0]])
        runtime_tracker.update(image=image)
        _results = runtime_tracker.get_track_results()
        tracker_results.append({
            "score": _results["score"].detach().cpu(),
            "category": _results["category"].detach().cpu(),
            "bbox": _results["bbox"].detach().cpu(),
            "id": _results["id"].detach().cpu(),
        })
        del image, _results
        if torch.cuda.is_available() and t % 200 == 0:
            torch.cuda.empty_cache()
    fps = (len(sequence_loader) - 10) / (time.time() - begin_time)
    return tracker_results, fps


if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Get runtime option:
    opt = runtime_option()
    cfg = yaml_to_dict(opt.config_path)

    # Loading super config:
    if opt.super_config_path is not None:  # the runtime option is priority
        cfg = load_super_config(cfg, opt.super_config_path)
    else:  # if not, use the default super config path in the config file
        cfg = load_super_config(cfg, cfg["SUPER_CONFIG_PATH"])

    # Combine the config and runtime into config dict:
    cfg = update_config(config=cfg, option=opt)

    # Call the "train_engine" function:
    submit_and_evaluate(config=cfg)

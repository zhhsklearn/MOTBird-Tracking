# Evaluation Protocol

## Main reported models

The paper reports three main identity-stability settings:

- `Stage2 baseline`: detector/tracker baseline without explicit ReID and motion fusion.
- `ReID+Motion`: explicit 128-D ReID embedding plus short-term motion and IoU association cues.
- `Temporal K=5`: temporal ReID prototype using the selected short-window configuration.

## Core configuration files

- `configs/r50_deformable_detr_mot_bird_bft.yaml`
- `configs/r50_deformable_detr_mot_bird_bft_stage2_30ep.yaml`
- `configs/stage3_test_reid_motion.yaml`
- `configs/stage3_test_reid_only.yaml`
- `configs/stage3_test_memory_only_from_stage2.yaml`
- `configs/stage3_test_reid_motion_memory.yaml`
- `configs/stage3_temporal_reid_motion.yaml`
- `configs/stage3_temporal_test_reid_motion.yaml`
- `configs/stage3_temporal_ablation_compact.json`

## Command templates

Run model inference and export MOTChallenge-style results:

```bash
python scripts/submit_and_evaluate.py \
  --data-root ./datasets \
  --config-path ./configs/stage3_test_reid_motion.yaml \
  --inference-model ./checkpoints/model.pth \
  --outputs-dir ./outputs \
  --inference-dataset BFT \
  --inference-split test \
  --inference-mode submit
```

Evaluate existing tracking outputs:

```bash
python scripts/evaluate_tracking.py \
  --data-root ./datasets \
  --tracker-dir ./outputs/tracker_results \
  --split test
```

Run paper experiment wrappers where the full repository layout is available:

```bash
python scripts/tools/run_stage3_experiments.py
python scripts/tools/run_stage3_temporal_full_experiment.py
python scripts/tools/run_same_detector_baselines.py
python scripts/tools/run_trackeval_motchallenge.py
```

Build the paper figures and downstream ecological-summary analysis after the
Stage2, ReID+Motion and Temporal K=5 tracking outputs have been exported:

```bash
python scripts/tools/build_figures_and_downstream.py
```

The downstream analysis matches tracker outputs to ground-truth boxes with
IoU >= 0.5 and then computes dwell-time error, path-length error, contact-network
error and habitat-use heatmap error. These summaries are intended to show how
tracking identity stability affects common video-derived ecological summaries;
they are not a replacement for a separate behavioral ecology study.

## Metrics

The paper reports HOTA, MOTA, IDF1, IDSW and Frag under TrackEval. Local IoU=0.5 diagnostics are used only for difficulty grouping and temporal-analysis sanity checks, and should not be mixed with TrackEval denominators.

## Reproducibility note

All same-detector baselines must use the same exported detector dump. This avoids attributing detector-quality differences to association logic.

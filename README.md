# MOTBird Tracking

This repository contains the code and configuration files used for the bird multi-object tracking experiments reported in our manuscript. The focus is on identity-stable tracking in natural bird videos, including the Stage2 baseline, ReID+Motion model, temporal ReID setting, and same-detector association baselines.

## Repository contents

- `configs/`: training and evaluation configuration files used in the experiments.
- `scripts/`: entry points for inference, tracking evaluation, detector-dump export, and threshold sweeps.
- `scripts/tools/`: experiment wrappers and summary scripts used to prepare the paper tables and figures.
- `docs/EVALUATION.md`: evaluation protocol and command examples.
- `docs/DATA_CARD.md`: notes on the dataset structure and data-access limits.
- `requirements-minimal.txt`: minimal Python package list.

## Data and checkpoints

The full source videos are not included in this repository because redistribution rights depend on the original video sources. Dataset splits, a small authorized sample subset, detector dumps, trained checkpoints, and prediction files can be shared separately where the source-video terms allow it.

If you want to reproduce the paper numbers, use the same split files and configuration files listed in `docs/EVALUATION.md`. The tracking outputs should be evaluated with the same TrackEval-style protocol described there.

## Environment

The experiments were run with Python 3.10 and PyTorch 2.x. The deformable attention operator needs to be compiled before full model inference.

```bash
conda create -n motbird python=3.10
conda activate motbird
conda install pyyaml tqdm matplotlib scipy pandas
pip install torch torchvision accelerate einops opencv-python pillow
```

Install TrackEval from its upstream repository or vendor it according to its license before running TrackEval metrics.

## Example commands

Run tracking inference:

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

Evaluate tracking outputs:

```bash
python scripts/evaluate_tracking.py \
  --data-root ./datasets \
  --tracker-dir ./outputs/tracker_results \
  --split test
```

## Citation

The final citation will be added after publication.


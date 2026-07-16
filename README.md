# MOTBird Tracking

This repository contains the complete tracking modules and experiment utilities used for the MOTBird manuscript. It covers the Stage 2 model, ReID+Motion association, the selected temporal ReID setting, same-detector OC-SORT/BoT-SORT baselines, TrackEval conversion, and sequence-level bootstrap analysis.

## Repository contents

- `models/`, `data/`, `structures/`, `utils/`, `log/`: complete model and data-loading source modules.
- `models/ops/`: source and build script for Multi-Scale Deformable Attention.
- `configs/`: tracking training and evaluation configurations used in the experiments.
- root Python files: training, inference, detector-dump export, and evaluation entry points.
- `tools/`: TrackEval conversion, official same-detector baselines, temporal experiments, bootstrap analysis, and paper-result summaries.
- `scripts/`: compatibility copies of the principal entry points.
- `docs/EVALUATION.md`: evaluation protocol and command examples.
- `docs/DATA_CARD.md`: notes on the dataset structure and data-access limits.
- `requirements-minimal.txt`: minimal Python package list.

## Data and checkpoints

The full source videos are not included. The videos were provided by Huai'an Zoo, Huai'an, Jiangsu, China, with permission for this research; public redistribution requires a separate explicit authorization. Dataset splits, checkpoints, detector dumps, or a sample subset will only be released under terms approved by the rights holder.

If you want to reproduce the paper numbers, use the same split files and configuration files listed in `docs/EVALUATION.md`. The tracking outputs should be evaluated with the same TrackEval-style protocol described there.

## Environment

The final local verification used Python 3.12, PyTorch 2.5.1+cu121, and an NVIDIA RTX 4090 D. Python 3.10 or 3.11 is recommended for a clean environment. The deformable attention operator must be compiled before model inference.

```bash
conda create -n motbird python=3.10
conda activate motbird
pip install -r requirements-minimal.txt
cd models/ops
python setup.py build install
cd ../..
```

Install TrackEval from its upstream repository or vendor it according to its license before running TrackEval metrics.

## Example commands

Run tracking inference:

```bash
python submit_and_evaluate.py \
  --data-root ./datasets \
  --config-path ./configs/stage3_test_reid_motion.yaml \
  --inference-model ./checkpoints/model.pth \
  --outputs-dir ./outputs \
  --inference-dataset BIRD_DARKLABEL \
  --inference-split test \
  --inference-mode submit
```

Evaluate tracking outputs:

```bash
python evaluate_tracking.py \
  --dataset-root ./datasets/BIRD_DARKLABEL \
  --tracker-dir ./outputs/tracker_results \
  --split test
```

Run the same-detector official baselines:

```bash
python tools/run_official_same_detector_baselines.py \
  --dump-dir ./detector_dump \
  --output-root ./baseline_outputs \
  --dataset-root ./datasets/BIRD_DARKLABEL \
  --methods official_ocsort official_botsort official_botsort_reid \
  --run-trackeval
```

## Attribution

MOTBird is derived from [MOTIP](https://github.com/MCG-NJU/MOTIP) and retains its Apache-2.0 license. See `NOTICE` for upstream attribution.

## Citation

The final bibliographic entry will be added after publication. During peer review, cite the repository URL and commit hash used for the submitted results.

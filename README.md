# MOTBird Tracking Release

This package is a reproducibility companion for the bird multi-object tracking manuscript. It contains the evaluation configurations and scripts needed to document the Stage2 baseline, ReID+Motion variants, temporal ReID variants and same-detector association baselines reported in the paper.

## What is included

- `configs/`: model and evaluation configuration files used for the paper experiments.
- `scripts/`: entry-point scripts for inference, detector-dump export and tracking evaluation.
- `scripts/tools/`: paper-specific experiment runners and result summarizers.
- `docs/EVALUATION.md`: exact evaluation protocol and command templates.
- `docs/DATA_CARD.md`: dataset-access boundary and suggested public subset structure.
- `LICENSE_PENDING.md`: licensing note for authors before public release.

## What is not included

The original video frames, trained checkpoints and any files restricted by the source-video usage terms are not bundled here. If data redistribution is not permitted, the recommended public release is:

1. code and evaluation configurations,
2. a small authorized sample subset,
3. detector dumps and prediction files for reproducibility checks,
4. an evaluation server or request-based access for the full benchmark.

## Minimal environment

The project was developed with Python 3.10+ and PyTorch 2.x. The Deformable Attention operator must be compiled before full model inference.

```bash
conda create -n motbird python=3.10
conda activate motbird
conda install pyyaml tqdm matplotlib scipy pandas
pip install torch torchvision accelerate einops opencv-python pillow
```

For TrackEval-style evaluation, install or vendor TrackEval according to its upstream license and documentation.

## Citation placeholder

Add the final article citation here after acceptance.


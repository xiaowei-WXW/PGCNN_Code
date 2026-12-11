# PGCNN_Code

## Overview

This repository contains the single-model PGCNN preprocessing, training and inference framework for fatigue-life prediction from dent-surface images. The numerical implementation and frozen training configuration are preserved. Research inputs, sample metadata, fitted artifacts and prediction outputs are not distributed with this code.

## Environment & Hardware

| Software | Recorded version |
|---|---|
| Python | 3.11.7 |
| PyTorch / torchvision | 2.4.0, CPU build / 0.19.0 |
| CUDA | Not used; `torch.version.cuda` is `None` |
| NumPy / SciPy | 1.26.4 / 1.13.1 |
| scikit-learn | 1.5.1 |
| OpenCV | 4.10.0, recorded Conda build |

| Original-run hardware field | Value |
|---|---|
| CPU | `<CPU model>` |
| RAM | `<RAM capacity>` |
| Operating system | `<OS and version>` |
| CPU threads | 8 |
| GPU | Not used |

Complete the placeholders only from verified original-run records. The environment lock targets Windows x86-64; installation into a fresh environment has not been re-tested for this release.

## Repository Structure

```text
.
|-- configs/config.yaml
|-- model.py
|-- data.py
|-- preprocess.py
|-- train.py
|-- predict.py
|-- utils.py
|-- environment.yml
|-- environment-win64.lock
|-- FILE_SHA256.json
|-- .gitattributes
`-- .gitignore
```

Only the listed framework files and this README are tracked. Update the `.gitignore` allowlist deliberately when adding source files. Keep research data and generated artifacts in ignored directories or outside the repository.

## Reproducibility Mapping

All parameter names refer to `configs/config.yaml`.

| Item | Code location | Parameter and value |
|---|---|---|
| Eq. 5 target transformation | `train.py:train_model`, `train.py:inverse_target` | `target_transform.pre_transform: log1p`; `target_transform.family: yeo-johnson`; `target_transform.standardize: true`; `target_transform.inverse_post_transform: expm1` |
| SE reduction ratio | `model.py:SEBlock` | `model.se.reduction: 16` |
| Convolutional and linear initialization | Module constructors in `model.py`; declaration checked in `utils.py:load_config` | `initialization.scheme: pytorch_default`; `initialization.kaiming_a: 2.23606797749979` (sqrt(5)) |
| Batch-normalization initialization | `model.py`; `utils.py:load_config` | `initialization.batch_norm_weight: 1.0`; `initialization.batch_norm_bias: 0.0` |
| Random seeds | `utils.py:seed_everything`; `train.py:train_model` | `seeds.initialization: 42` for Python, NumPy and PyTorch; `seeds.training: 100042` for the subsequent PyTorch reseed only |
| Training settings | `train.py:train_model` | `training.epochs: 200`; `training.batch_size: 8`; the 200 recorded `training.learning_rates` |

Initialization is not reapplied after module construction. The original `torch.manual_seed` call also seeds CUDA generators; CUDA training has not been tested. Exact reproduction of the paper's numerical results requires access to the original research data and fitted artifacts.

## Usage

Clone the repository and install the recorded environment. Access to the repository is required while it is private.

```bash
git clone https://github.com/xiaowei-WXW/PGCNN_Code.git
cd PGCNN_Code
conda create --name pgcnn-paper --file environment-win64.lock
conda activate pgcnn-paper
```

Supply your own inputs using these formats:

| Input | Required format |
|---|---|
| FEM manifest | CSV with a `label` column containing lifetime in cycles. Add `raw_file`, relative to the raw-data root, when reconstructing images from XYZ files. |
| Prepared training pack | NPZ with `images` and `prior` uint8 arrays, both shaped `(N, 256, 256)`, in manifest row order. The prior is used in the training loss; the network receives the image only. |
| Raw FEM surface | Comma-delimited, header-free XYZ text files with three coordinate columns. |
| External scan manifest | CSV with `Case`, `raw_file`, `oblique` and `Actual` columns. `oblique` uses `True` or `False`; `Actual` is reference lifetime in cycles. |
| External scan | Registered XYZ NumPy array with shape `(N_points, 3)`. Registration is performed before this workflow. |

The commands below assume privately supplied manifests and inputs under `data/`, which is ignored by Git. Reconstruct the training pack if starting from raw FEM surfaces:

```bash
python preprocess.py --config configs/config.yaml --manifest data/FEM_cases.csv --raw-root data/raw --output outputs/training_pack.npz
```

Train using the prepared pack:

```bash
python train.py --config configs/config.yaml --manifest data/FEM_cases.csv --prepared-pack outputs/training_pack.npz --output outputs/training
```

A partial run resumes with the same output directory. A completed directory is protected from overwrite. Evaluate the trained model on its FEM training cases:

```bash
python predict.py --mode fem --checkpoint outputs/training/model.pth --transformer outputs/training/target_transformer.joblib --prepared-pack outputs/training_pack.npz --output outputs/fem_predictions.csv
```

These are in-sample predictions. For external scans, use the same fitted calibration as the model's training inputs. The preprocessing sidecar records it under `calibration`; export that object without changing its values:

```bash
python -c "import json; from pathlib import Path; p=Path('outputs/training_pack.json'); Path('outputs/calibration.json').write_text(json.dumps(json.loads(p.read_text(encoding='utf-8'))['calibration']), encoding='utf-8')"
python predict.py --mode external --checkpoint outputs/training/model.pth --transformer outputs/training/target_transformer.joblib --calibration outputs/calibration.json --external-root data/experimental_inputs --cases data/external_cases.csv --output outputs/external_predictions.csv
```

If supplying an existing prepared pack, also supply its matching calibration JSON with `crop_span`, `zmin` and `zmax`. Training outputs, fitted parameters and predictions remain in ignored directories and are not part of this release.

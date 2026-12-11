import json
import math
import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent


def load_config(path):
    with Path(path).open(encoding='utf-8') as file:
        config = yaml.safe_load(file)
    init = config['initialization']
    expected = dict(scheme='pytorch_default', kaiming_a=math.sqrt(5),
                    kaiming_mode='fan_in', kaiming_nonlinearity='leaky_relu',
                    batch_norm_weight=1.0, batch_norm_bias=0.0)
    if init != expected:
        raise ValueError('The published implementation uses unchanged PyTorch default initialization.')
    if config['runtime']['device'] != 'cpu':
        raise ValueError('The recorded experiments and equivalence checks use CPU execution.')
    transform = config['target_transform']
    if transform['pre_transform'] != 'log1p' or transform['inverse_post_transform'] != 'expm1':
        raise ValueError('The published target transform uses log1p and expm1.')
    fixed = dict(reconstruction='linear', missing_height='training_zmax', orientation='flipud',
                 image_resize='bilinear', rotation_interpolation='nearest', rotation_fill=0,
                 prior_threshold='mean', gradient_edge_order=1, prior_resize='bilinear',
                 prior_align_corners=False, huber_reduction='mean', alignment_reduction='mean',
                 parameter_dtype='float32', tensor_layout='channels_last', conv_dilation=1,
                 conv_groups=1, conv_padding_mode='zeros', pool_ceil_mode=False,
                 loader_drop_last=False, loader_pin_memory=False, target_copy=True)
    if config['fixed_operations'] != fixed:
        raise ValueError('Fixed numerical operations must match the published implementation.')
    if len(config['training']['learning_rates']) != config['training']['epochs']:
        raise ValueError('The frozen learning-rate sequence must contain one value per epoch.')
    return config


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    # PyTorch 2.4 manual_seed also seeds CUDA generators.
    torch.manual_seed(seed)


def configure_runtime(config):
    runtime = config['runtime']
    for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
        os.environ[key] = str(runtime['startup_threads'])
    torch.set_num_threads(runtime['torch_threads'])
    torch.set_num_interop_threads(runtime['interop_threads'])
    cv2.setNumThreads(runtime['opencv_threads'])
    return threadpool_limits(runtime['blas_threads'])


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def save_torch(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    invalid = int((~np.isfinite(predicted) | (predicted <= 0)).sum())
    if invalid:
        return dict(n=len(actual), invalid_predictions=invalid,
                    MAE=None, RMSE=None, R2=None, MAPE=None)
    error = predicted - actual
    denominator = np.sum((actual - actual.mean()) ** 2)
    return dict(n=len(actual), invalid_predictions=0,
                MAE=float(abs(error).mean()), RMSE=float(np.sqrt(np.mean(error ** 2))),
                R2=float(1 - np.sum(error ** 2) / denominator) if denominator else None,
                MAPE=float(100 * np.mean(abs(error) / actual)))

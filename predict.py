import argparse
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.interpolate import griddata
from torch.nn import functional as F

from data import load_pack
from model import OptimizedFatigueNet
from train import predict
from utils import ROOT, configure_runtime, load_config


def spatial(array, config):
    height, width = config['preprocessing']['network_size']
    resized = np.asarray(Image.fromarray(array).resize(
        tuple(config['preprocessing']['encoded_size']), Image.Resampling.BILINEAR))
    top, left = (resized.shape[0]-height)//2, (resized.shape[1]-width)//2
    return resized[top:top+height, left:left+width]


def external_image(points, oblique, fitted, config):
    prep = config['preprocessing']
    span = fitted['crop_span']
    grid = np.linspace(-span/2, span/2, prep['reconstruction_size'])
    xx, yy = np.meshgrid(grid, grid)
    xy = points[:, :2]-points[points[:, 2].argmin(), :2]
    keep = (np.all(abs(xy) <= span/2+config['external']['oblique_crop_margin_mm'], axis=1)
            if oblique else np.ones(len(points), bool))
    height = griddata(xy[keep], points[keep, 2], (xx, yy), method='linear', fill_value=np.nan)
    assert np.isfinite(height).all()
    encoded = np.flipud(((np.clip(height, fitted['zmin'], fitted['zmax'])-fitted['zmin']) /
                         (fitted['zmax']-fitted['zmin']+prep['encoding_epsilon']) *
                         prep['intensity_scale']).astype(np.uint8))
    enhanced = cv2.createCLAHE(clipLimit=prep['clahe_clip_limit'],
                               tileGridSize=tuple(prep['clahe_tile_grid'])).apply(encoded)
    image = (enhanced/prep['intensity_scale']).astype(np.float32)
    smooth = cv2.GaussianBlur(image, tuple(prep['gaussian_kernel']), prep['gaussian_sigma'])
    gy, gx = np.gradient(smooth)
    gyy, _ = np.gradient(gy)
    _, gxx = np.gradient(gx)
    kappa = abs(gxx+gyy)
    threshold = kappa.copy()
    threshold[threshold < kappa.mean()] = 0
    lo, hi = float(threshold.min()), float(threshold.max())
    prior = (threshold-lo)/(hi-lo) if hi > lo else np.zeros_like(threshold)
    resized_prior = spatial((prior*prep['intensity_scale']).astype(np.uint8), config).astype(np.float32)/prep['intensity_scale']
    target = F.interpolate(torch.from_numpy(resized_prior.copy())[None, None],
                           tuple(config['loss']['target_grid']), mode='bilinear',
                           align_corners=False).numpy()[0, 0]
    network_image = spatial(enhanced, config)
    x = torch.from_numpy(network_image.copy())[None, None].float().div(prep['intensity_scale'])
    x = x.sub(prep['normalization_mean'][0]).div(prep['normalization_std'][0])
    return x.contiguous(memory_format=torch.channels_last), dict(
        I0=encoded, J=image, Js=smooth, kappa=kappa, kappa_aligned=spatial(kappa, config),
        M0=prior, M=resized_prior, Mf=target, I=x[0, 0].numpy())


def explain_external(model, x, fields, transformer, config):
    captured = {}
    hook = model.layer4[-1].register_forward_hook(lambda module, inputs, out: captured.update(value=out))
    try:
        output = model(x)
        features = captured['value']
        gradient = torch.autograd.grad(output.sum(), features)[0]
        features = features[0].detach().numpy()
        gradient = gradient[0].detach().numpy()
        weights = model.fc.weight[0].detach().numpy()
        signed = (features*gradient.mean((1, 2))[:, None, None]).sum(0)
        normalized = signed/(abs(signed).max()+config['external']['signed_map_epsilon'])
        response = np.maximum(features.mean(0), 0)
        response = response/(response.max()+config['loss']['attention_epsilon'])
        prediction = float(np.expm1(transformer.inverse_transform(output.detach().numpy()))[0, 0])
        fields.update(A=response, G=signed, Gn=normalized, features=features,
                      gradients=gradient, fc_weights=weights)
        return prediction, fields
    finally:
        hook.remove()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT/'configs/config.yaml')
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/model.pth')
    parser.add_argument('--transformer', type=Path, default=ROOT/'checkpoints/target_transformer.joblib')
    parser.add_argument('--calibration', type=Path, default=ROOT/'checkpoints/calibration.json')
    parser.add_argument('--prepared-pack', type=Path, default=ROOT/'data/processed/training_pack.npz')
    parser.add_argument('--mode', choices=['fem', 'external'], default='fem')
    parser.add_argument('--external-root', type=Path, default=ROOT/'data/experimental_inputs')
    parser.add_argument('--cases', type=Path, default=ROOT/'data/external_cases.csv')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/predictions.csv')
    args = parser.parse_args()
    config = load_config(args.config)
    limits = configure_runtime(config)
    model = OptimizedFatigueNet(config['model']).to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True))
    model.eval()
    transformer = joblib.load(args.transformer)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == 'fem':
        values = predict(model, load_pack(args.prepared_pack), transformer, config)
        result = pd.DataFrame(dict(Sample_ID=np.arange(len(values)), Prediction=np.asarray(values, dtype=np.float64)))
    else:
        import json
        fitted = json.loads(args.calibration.read_text())
        rows, arrays = [], {}
        for case in pd.read_csv(args.cases).itertuples():
            x, fields = external_image(np.load(args.external_root/case.raw_file), case.oblique, fitted, config)
            value, fields = explain_external(model, x, fields, transformer, config)
            rows.append(dict(Case=case.Case, Actual=case.Actual, Prediction=value,
                             APE_percent=100*abs(value-case.Actual)/case.Actual))
            arrays.update({case.Case+'__'+key: value for key, value in fields.items()})
        np.savez_compressed(args.output.with_suffix('.npz'), **arrays)
        result = pd.DataFrame(rows)
    result.to_csv(args.output, index=False, float_format='%.17g')
    print(result.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()

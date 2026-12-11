from pathlib import Path
import io

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.interpolate import griddata
from torchvision import transforms
import torchvision.transforms.functional as TF


def calibration(manifest, raw_root, fit_ids, config):
    rows = []
    for row in manifest.itertuples():
        a = np.loadtxt(Path(raw_root) / row.raw_file, delimiter=',', usecols=(0, 1, 2))
        x, y, z = a.T
        k = np.argmin(z)
        assert np.isfinite(a).all()
        rows.append(dict(zmin=float(z.min()), zmax=float(z.max()),
                         safe_span=float(2 * min(x[k]-x.min(), x.max()-x[k],
                                                 y[k]-y.min(), y.max()-y[k]))))
    # Preserve the original geometry-statistics CSV round trip.
    selected = pd.read_csv(io.StringIO(pd.DataFrame(rows).to_csv(index=False))).iloc[fit_ids]
    return dict(crop_span=float(selected.safe_span.min() * config['crop_safety_factor']),
                zmin=float(selected.zmin.min()), zmax=float(selected.zmax.max()))


def encode_height(height, fitted, config):
    z = np.nan_to_num(height, nan=fitted['zmax'])
    z = np.clip(z, fitted['zmin'], fitted['zmax'])
    return np.flipud(((z-fitted['zmin']) /
                     (fitted['zmax']-fitted['zmin']+config['encoding_epsilon']) *
                     config['intensity_scale']).astype(np.uint8))


def enhance_and_prior(encoded, config):
    enhanced = cv2.createCLAHE(clipLimit=config['clahe_clip_limit'],
                               tileGridSize=tuple(config['clahe_tile_grid'])).apply(encoded)
    smooth = cv2.GaussianBlur((enhanced / config['intensity_scale']).astype(np.float32),
                              tuple(config['gaussian_kernel']), config['gaussian_sigma'])
    gy, gx = np.gradient(smooth)
    gyy, _ = np.gradient(gy)
    _, gxx = np.gradient(gx)
    prior = abs(gxx + gyy)
    prior[prior < prior.mean()] = 0
    if prior.max() > 0:
        prior = (prior-prior.min()) / prior.max()
    size = tuple(config['encoded_size'])
    image = np.array(Image.fromarray(enhanced).resize(size, Image.Resampling.BILINEAR))
    target = np.array(Image.fromarray((prior*config['intensity_scale']).astype(np.uint8))
                      .resize(size, Image.Resampling.BILINEAR))
    return image, target


def prepare_pack(manifest, raw_root, fitted, config):
    n = config['reconstruction_size']
    grid = np.linspace(-fitted['crop_span']/2, fitted['crop_span']/2, n)
    gx, gy = np.meshgrid(grid, grid)
    images = np.empty((len(manifest), *config['encoded_size']), np.uint8)
    prior = np.empty_like(images)
    for i, row in enumerate(manifest.itertuples()):
        a = np.loadtxt(Path(raw_root) / row.raw_file, delimiter=',', usecols=(0, 1, 2))
        x, y, z = a.T
        k = np.argmin(z)
        height = griddata((x-x[k], y-y[k]), z, (gx, gy), method='linear', fill_value=np.nan)
        images[i], prior[i] = enhance_and_prior(encode_height(height, fitted, config), config)
    return dict(images=images, prior=prior)


def load_pack(path):
    with np.load(path) as arrays:
        return {key: arrays[key] for key in arrays.files}


class Dataset(torch.utils.data.Dataset):
    def __init__(self, pack, ids, targets, train, config):
        self.pack, self.ids, self.targets, self.train = pack, list(ids), targets, train
        self.config = config

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, j):
        i = self.ids[j]
        image = Image.fromarray(self.pack['images'][i])
        prior = Image.fromarray(self.pack['prior'][i])
        size = tuple(self.config['network_size'])
        if self.train:
            t, l, h, w = transforms.RandomCrop.get_params(image, size)
            image = TF.crop(image, t, l, h, w)
            prior = TF.crop(prior, t, l, h, w)
            if bool(torch.rand(1) > self.config['hflip_threshold']):
                image, prior = TF.hflip(image), TF.hflip(prior)
            angle = float(transforms.RandomRotation.get_params(self.config['rotation_degrees']))
            image, prior = TF.rotate(image, angle), TF.rotate(prior, angle)
        else:
            image, prior = TF.center_crop(image, size), TF.center_crop(prior, size)
        return (TF.normalize(TF.to_tensor(image), self.config['normalization_mean'],
                             self.config['normalization_std']),
                torch.tensor(self.targets[i], dtype=torch.float32), TF.to_tensor(prior))


def loader(pack, ids, targets, train, config):
    return torch.utils.data.DataLoader(
        Dataset(pack, ids, targets, train, config['preprocessing']),
        batch_size=config['training']['batch_size'], shuffle=train,
        num_workers=config['runtime']['loader_workers'])

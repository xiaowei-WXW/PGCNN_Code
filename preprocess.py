import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data import calibration, prepare_pack
from utils import ROOT, configure_runtime, load_config, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT/'configs/config.yaml')
    parser.add_argument('--manifest', type=Path, default=ROOT/'data/FEM_cases.csv')
    parser.add_argument('--raw-root', type=Path, default=ROOT/'data/raw')
    parser.add_argument('--output', type=Path, default=ROOT/'data/processed/reconstructed_pack.npz')
    parser.add_argument('--fit-ids', type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    limits = configure_runtime(config)
    manifest = pd.read_csv(args.manifest)
    fit_ids = np.loadtxt(args.fit_ids, dtype=int, ndmin=1) if args.fit_ids else np.arange(len(manifest))
    fitted = calibration(manifest, args.raw_root, fit_ids, config['preprocessing'])
    pack = prepare_pack(manifest, args.raw_root, fitted, config['preprocessing'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **pack)
    save_json(args.output.with_suffix('.json'), dict(calibration=fitted, fit_ids=fit_ids.tolist()))


if __name__ == '__main__':
    main()

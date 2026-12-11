import argparse
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import PowerTransformer
from torch import nn
from torch.nn import functional as F

from data import load_pack, loader
from model import OptimizedFatigueNet
from utils import ROOT, configure_runtime, load_config, metrics, save_json, save_torch, seed_everything


def attention(model, config):
    a = F.relu(model.feature.mean(1, keepdim=True))
    return a / (a.flatten(1).max(1).values[:, None, None, None] +
                config['loss']['attention_epsilon'])


def inverse_target(transformer, values):
    with np.errstate(all='ignore'):
        return np.expm1(transformer.inverse_transform(np.asarray(values)[:, None]).ravel())


def predict(model, pack, transformer, config):
    model.eval()
    output = []
    with torch.inference_mode():
        for x, _, _ in loader(pack, range(len(pack['images'])), np.zeros(len(pack['images'])), False, config):
            output.extend(model(x.contiguous(memory_format=torch.channels_last)).numpy().ravel())
    return inverse_target(transformer, output)


def clean_alignment(model, pack, config):
    state = torch.get_rng_state(), np.random.get_state(), random.getstate(), model.training
    results, losses = [], []
    diagnostic = config['diagnostics']
    size = config['loss']['target_grid']
    h, w = config['preprocessing']['network_size']
    top = (pack['images'].shape[1]-h)//2
    left = (pack['images'].shape[2]-w)//2
    try:
        model.eval()
        with torch.inference_mode():
            for first in range(0, len(pack['images']), diagnostic['batch_size']):
                ids = np.arange(first, min(first+diagnostic['batch_size'], len(pack['images'])))
                images = pack['images'][ids, top:top+h, left:left+w].copy()
                prep = config['preprocessing']
                x = torch.from_numpy(images)[:, None].float().div(prep['intensity_scale'])
                x = x.sub(prep['normalization_mean'][0]).div(prep['normalization_std'][0])
                model(x.contiguous(memory_format=torch.channels_last))
                a = attention(model, config).numpy()[:, 0]
                source = torch.from_numpy(pack['prior'][ids, top:top+h, left:left+w].copy())[:, None].float()/prep['intensity_scale']
                target = F.interpolate(source, tuple(size), mode='bilinear', align_corners=False).numpy()[:, 0]
                for i, one, two in zip(ids, a, target):
                    one, two = one.astype(float).ravel(), two.astype(float).ravel()
                    defined = min(one.std(), two.std()) > diagnostic['pcc_min_std']
                    results.append(dict(Sample_ID=int(i), PCC=float(np.corrcoef(one, two)[0, 1])
                                        if defined else np.nan, Defined=defined))
                    losses.append(float(np.mean((one-two)**2)))
    finally:
        model.train(state[3])
        torch.set_rng_state(state[0])
        np.random.set_state(state[1])
        random.setstate(state[2])
    return results, float(np.mean(losses))


def train_model(pack, labels, config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    transform = config['target_transform']
    # Eq. (5): log1p followed by standardized Yeo-Johnson.
    transformer = PowerTransformer(method=transform['family'], standardize=transform['standardize'])
    transformer.fit(np.log1p(labels)[:, None])
    joblib.dump(transformer, output/'target_transformer.joblib')
    seed_everything(config['seeds']['initialization'])
    model = OptimizedFatigueNet(config['model'])
    model.layer4[-1].register_forward_hook(lambda module, inputs, out: setattr(model, 'feature', out))
    model = model.to(memory_format=torch.channels_last)
    torch.manual_seed(config['seeds']['training'])
    torch.use_deterministic_algorithms(config['runtime']['deterministic_algorithms'])
    training = config['training']
    optimizer = torch.optim.AdamW(model.parameters(), lr=training['learning_rate'],
                                  weight_decay=training['weight_decay'], **config['optimizer'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, training['epochs'], eta_min=training['learning_rate']*training['eta_min_factor'])
    criterion = nn.HuberLoss(delta=config['loss']['huber_delta'])
    targets = np.zeros(len(labels))
    targets[:] = transformer.transform(np.log1p(labels)[:, None]).ravel()
    history, pcc_history, pcc_cases = [], [], []
    start = 0
    resume = output/'resume.pth'
    if resume.exists():
        saved = torch.load(resume, weights_only=False)
        if saved['config'] != config:
            raise ValueError('Resume configuration differs from the saved training configuration.')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        history, pcc_history, pcc_cases = saved['history'], saved['pcc_history'], saved['pcc_cases']
        start = saved['epoch']
        torch.set_rng_state(saved['torch_rng'])
        np.random.set_state(saved['numpy_rng'])
        random.setstate(saved['python_rng'])
    batches = loader(pack, range(len(labels)), targets, True, config)
    for epoch in range(start, training['epochs']):
        clock = time.perf_counter()
        # Replay the 200 recorded rates rather than recomputing a cosine curve.
        for group in optimizer.param_groups:
            group['lr'] = training['learning_rates'][epoch]
        model.train()
        total = regression = physical = 0.
        count = 0
        loss_config = config['loss']
        physical_epoch = epoch*loss_config['schedule_epochs']/training['epochs']
        weight = (loss_config['lambda_initial'] if physical_epoch < loss_config['warm_epochs'] else
                  loss_config['lambda_initial']-(loss_config['lambda_initial']-loss_config['lambda_min'])*
                  (physical_epoch-loss_config['warm_epochs']) /
                  (loss_config['schedule_epochs']-loss_config['warm_epochs']))
        for x, y, prior in batches:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x.contiguous(memory_format=torch.channels_last))
            huber = criterion(prediction, y[:, None])
            alignment = F.mse_loss(attention(model, config), F.interpolate(
                prior, tuple(loss_config['target_grid']), mode='bilinear', align_corners=False))
            loss = huber + weight*alignment
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training objective.')
            loss.backward()
            optimizer.step()
            n = len(x)
            count += n
            total += loss.item()*n
            regression += huber.item()*n
            physical += alignment.item()*n
        history.append(dict(epoch=epoch+1, learning_rate=optimizer.param_groups[0]['lr'],
                            lambda_weight=weight, train_total=total/count,
                            train_Huber=regression/count, train_alignment=physical/count,
                            seconds=time.perf_counter()-clock))
        pd.DataFrame(history).to_csv(output/'training_history.csv', index=False)
        rows, clean_loss = clean_alignment(model, pack, config)
        finite = np.array([row['PCC'] for row in rows if row['Defined']])
        pcc_history.append(dict(epoch=epoch+1, PCC_mean=float(finite.mean()) if len(finite) else None,
                                PCC_case_SD=float(finite.std(ddof=1)) if len(finite)>1 else None,
                                Defined=len(finite), Total=len(labels), Clean_L_phy=clean_loss))
        pcc_cases.extend(dict(epoch=epoch+1, **row) for row in rows)
        pd.DataFrame(pcc_history).to_csv(output/'clean_FEM_alignment_by_epoch.csv', index=False)
        save_json(output/'progress.json', dict(epoch=epoch+1, maximum_epochs=training['epochs']))
        if (epoch+1) % training['checkpoint_every'] == 0 or epoch+1 == training['epochs']:
            pd.DataFrame(pcc_cases).to_csv(output/'clean_FEM_PCC_by_case_and_epoch.csv', index=False)
            save_torch(dict(config=config, epoch=epoch+1, model=model.state_dict(),
                            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                            history=history, pcc_history=pcc_history, pcc_cases=pcc_cases,
                            torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                            python_rng=random.getstate()), resume)
        print(f"Epoch {epoch+1}/{training['epochs']} loss={total/count:.10f}", flush=True)
    model.eval()
    save_torch(model.state_dict(), output/'model.pth')
    values = predict(model, pack, transformer, config)
    pd.DataFrame(dict(Sample_ID=np.arange(len(labels)), Actual=labels,
                      Prediction=np.asarray(values, dtype=np.float64))).to_csv(output/'predictions.csv', index=False)
    save_json(output/'COMPLETE.json', dict(epochs=training['epochs'], training_samples=len(labels),
                                         checkpoint='final_epoch', metrics=metrics(labels, values)))
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT/'configs/config.yaml')
    parser.add_argument('--manifest', type=Path, default=ROOT/'data/FEM_cases.csv')
    parser.add_argument('--prepared-pack', type=Path, default=ROOT/'data/processed/training_pack.npz')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/training')
    args = parser.parse_args()
    config = load_config(args.config)
    limits = configure_runtime(config)
    if (args.output/'COMPLETE.json').exists():
        raise FileExistsError('Completed output exists; use another --output directory.')
    args.output.mkdir(parents=True, exist_ok=True)
    snapshot = args.output/'config.yaml'
    if snapshot.exists() and load_config(snapshot) != config:
        raise ValueError('The output directory contains a different configuration.')
    if not snapshot.exists():
        snapshot.write_text(args.config.read_text(encoding='utf-8'), encoding='utf-8')
    manifest = pd.read_csv(args.manifest)
    pack = load_pack(args.prepared_pack)
    if len(manifest) != len(pack['images']):
        raise ValueError('Manifest and image-pack lengths differ.')
    train_model(pack, manifest.label.to_numpy(), config, args.output)


if __name__ == '__main__':
    main()

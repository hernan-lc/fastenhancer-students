#!/usr/bin/env python3
"""Materialize deterministic on-the-fly training mixtures for teacher labeling."""
import argparse, json, random, sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from utils import get_hparams
from utils.data.ns_on_the_fly import NSOnTheFlyDataset, SNRMixer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/fastenhancer_48khz/t_v2_finetune_early_lowlr.yaml')
    ap.add_argument('--out', required=True)
    ap.add_argument('--count', type=int, default=8192)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--seed', type=int, default=20251212)
    args = ap.parse_args()
    h = get_hparams(args.config, save=False, params=[])
    out = Path(args.out)
    noisy_dir = out / 'noisy'
    target_dir = out / 'target_orig'
    noisy_dir.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    ds = NSOnTheFlyDataset(h.data, keys=['clean', 'noise', 'rir', 'is_reverb', 'filename'], mode='train', verbose=True)
    mixer = SNRMixer(
        sr=h.data.sampling_rate,
        **h.data.snr_mixer,
        clean_only_prob=getattr(h.data, 'clean_only_prob', 0.0),
        noise_only_prob=getattr(h.data, 'noise_only_prob', 0.0),
        silence_prob=getattr(h.data, 'silence_prob', 0.0),
        reverb=getattr(h.data, 'reverb', None),
    )
    meta_path = out / f'manifest-{args.start:06d}.jsonl'
    end = min(args.start + args.count, len(ds) if args.count < 0 else args.start + args.count)
    with meta_path.open('w') as mf:
        for start in range(args.start, end, args.batch_size):
            n = min(args.batch_size, end - start)
            rows = []
            for i in range(start, start + n):
                random.seed(args.seed + i)
                np.random.seed((args.seed + i) % (2**32))
                torch.manual_seed(args.seed + i)
                rows.append(ds[i])
            clean = torch.stack([r['clean'] for r in rows])
            noise = torch.stack([r['noise'] for r in rows])
            rir = torch.stack([r['rir'] for r in rows])
            rev = torch.tensor([r['is_reverb'] for r in rows], dtype=torch.bool)
            with torch.no_grad():
                target, eff_noise, noisy = mixer(clean, noise, rir, rev)
            for j, i in enumerate(range(start, start + n)):
                name = f'distill_{i:06d}.wav'
                sf.write(noisy_dir / name, noisy[j].numpy().astype(np.float32), h.data.sampling_rate, subtype='FLOAT')
                sf.write(target_dir / name, target[j].numpy().astype(np.float32), h.data.sampling_rate, subtype='FLOAT')
                mf.write(json.dumps({
                    'file': name,
                    'index': i,
                    'is_reverb': bool(rev[j]),
                    'clean_sources': rows[j]['filename']['clean'],
                    'noise_sources': rows[j]['filename']['noise'],
                }, sort_keys=True) + '\n')
            print(f'{start+n}/{end}', flush=True)
    print(out)


if __name__ == '__main__':
    sys.exit(main())

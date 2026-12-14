#!/usr/bin/env python3
"""Evaluate a FastEnhancer checkpoint on paired clean/noisy WAV directories."""
import argparse, json, time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from utils import get_hparams
from wrappers.ns import get_model


def si_sdr(est, ref, eps=1e-8):
    est = est - est.mean(); ref = ref - ref.mean()
    alpha = float(np.dot(est, ref) / (np.dot(ref, ref) + eps))
    target = alpha * ref
    noise = est - target
    return 10 * np.log10((np.dot(target, target) + eps) / (np.dot(noise, noise) + eps))


def snr(est, ref, eps=1e-8):
    return 10 * np.log10((np.dot(ref, ref) + eps) / (np.dot(ref - est, ref - est) + eps))


def load_model(config, checkpoint, device):
    h = get_hparams(config, save=False, params=[])
    model = get_model(h)
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = ck.get('model', ck)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    return model, ck.get('epoch'), h.model_kwargs.hop_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/fastenhancer_48khz/t_v2.yaml')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--clean-dir', required=True)
    ap.add_argument('--noisy-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--save-audio', default='')
    args = ap.parse_args()
    model, epoch, hop = load_model(args.config, args.checkpoint, args.device)
    clean_dir = Path(args.clean_dir); noisy_dir = Path(args.noisy_dir)
    files = sorted(p.name for p in clean_dir.glob('*.wav') if (noisy_dir / p.name).exists())
    if args.limit: files = files[:args.limit]
    rows = []
    t0 = time.perf_counter()
    audio_seconds = 0.0
    if args.save_audio: Path(args.save_audio).mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(files, 1):
        clean, sr = sf.read(clean_dir / name, dtype='float32')
        noisy, nsr = sf.read(noisy_dir / name, dtype='float32')
        if sr != nsr: raise ValueError(f'sr mismatch {name}')
        n = min(len(clean), len(noisy)); n = n // hop * hop
        clean = clean[:n]; noisy = noisy[:n]
        with torch.no_grad():
            x = torch.from_numpy(noisy[None]).to(args.device)
            y, _ = model(x)
            est = y[0].detach().cpu().numpy().astype(np.float32)
        m = min(len(est), len(clean))
        est = est[:m]; ref = clean[:m]; inp = noisy[:m]
        row = {
            'file': name,
            'seconds': m / sr,
            'si_sdr_in': float(si_sdr(inp, ref)),
            'si_sdr': float(si_sdr(est, ref)),
            'snr_in': float(snr(inp, ref)),
            'snr': float(snr(est, ref)),
            'est_peak': float(np.max(np.abs(est)) if len(est) else 0),
            'ref_rms': float(np.sqrt(np.mean(ref ** 2))),
            'err_rms': float(np.sqrt(np.mean((est - ref) ** 2))),
        }
        row['si_sdr_delta'] = row['si_sdr'] - row['si_sdr_in']
        row['snr_delta'] = row['snr'] - row['snr_in']
        rows.append(row)
        audio_seconds += row['seconds']
        if args.save_audio: sf.write(Path(args.save_audio) / name, est, sr)
        if i % 100 == 0: print('done', i, flush=True)
    def mean(k): return float(np.mean([r[k] for r in rows])) if rows else float('nan')
    def median(k): return float(np.median([r[k] for r in rows])) if rows else float('nan')
    edge_markers = ('clean_only', 'noise_only', 'silence', 'pause_mix')
    paired = [r for r in rows if not any(x in r['file'] for x in edge_markers)]
    def pmean(k): return float(np.mean([r[k] for r in paired])) if paired else float('nan')
    def pmedian(k): return float(np.median([r[k] for r in paired])) if paired else float('nan')
    summary = {
        'checkpoint': str(args.checkpoint), 'epoch': epoch, 'files': len(rows),
        'audio_seconds': audio_seconds, 'wall_seconds': time.perf_counter() - t0,
        'mean_si_sdr_in': mean('si_sdr_in'), 'mean_si_sdr': mean('si_sdr'),
        'median_si_sdr_in': median('si_sdr_in'), 'median_si_sdr': median('si_sdr'),
        'mean_si_sdr_delta': mean('si_sdr_delta'), 'median_si_sdr_delta': median('si_sdr_delta'),
        'mean_snr_in': mean('snr_in'), 'mean_snr': mean('snr'),
        'mean_snr_delta': mean('snr_delta'), 'median_snr_delta': median('snr_delta'),
        'paired_files': len(paired),
        'paired_mean_si_sdr_in': pmean('si_sdr_in'), 'paired_mean_si_sdr': pmean('si_sdr'),
        'paired_median_si_sdr': pmedian('si_sdr'),
        'paired_mean_si_sdr_delta': pmean('si_sdr_delta'),
        'paired_median_si_sdr_delta': pmedian('si_sdr_delta'),
        'paired_mean_snr': pmean('snr'), 'paired_mean_snr_delta': pmean('snr_delta'),
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w') as f:
        f.write(json.dumps({'summary': summary}, sort_keys=True) + '\n')
        for r in rows: f.write(json.dumps(r, sort_keys=True) + '\n')
    print(json.dumps(summary, indent=2, sort_keys=True))

if __name__ == '__main__': main()

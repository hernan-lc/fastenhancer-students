#!/usr/bin/env python3
"""Evaluate one checkpoint once against preserve-reverb, early-reverb and dry references."""
import argparse, json, time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from evaluate_pairs import load_model, si_sdr, snr

TARGETS = [('preserve', 'clean'), ('early', 'clean_early'), ('dry', 'clean_dry')]
EDGE_MARKERS = ('clean_only', 'noise_only', 'silence', 'pause_mix')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/fastenhancer_48khz/t_v2_finetune.yaml')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--root', default='/home/ubuntu/datasets/v2/generated_mt')
    ap.add_argument('--split', default='valid')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--save-audio', default='')
    args = ap.parse_args()
    model, epoch, hop = load_model(args.config, args.checkpoint, args.device)
    root = Path(args.root) / args.split
    files = sorted(p.name for p in (root / 'noisy').glob('*.wav'))
    rows = []
    t0 = time.perf_counter()
    audio_seconds = 0.0
    if args.save_audio: Path(args.save_audio).mkdir(parents=True, exist_ok=True)
    for name in files:
        noisy, sr = sf.read(root / 'noisy' / name, dtype='float32')
        refs = {}
        for label, subdir in TARGETS:
            ref, rs = sf.read(root / subdir / name, dtype='float32')
            if rs != sr: raise ValueError(f'sr mismatch {name}')
            refs[label] = ref
        n = min([len(noisy), *(len(x) for x in refs.values())]) // hop * hop
        noisy = noisy[:n]
        refs = {k: x[:n] for k, x in refs.items()}
        with torch.no_grad():
            x = torch.from_numpy(noisy[None]).to(args.device)
            y, _ = model(x)
            est = y[0].detach().cpu().numpy().astype(np.float32)[:n]
        row = {'file': name, 'seconds': n / sr,
               'est_peak': float(np.max(np.abs(est)) if len(est) else 0),
               'err_rms_preserve': float(np.sqrt(np.mean((est - refs['preserve']) ** 2)))}
        for ref_label, _ in TARGETS:
            ref = refs[ref_label]
            row[f'si_sdr_input_{ref_label}'] = float(si_sdr(noisy, ref))
            row[f'snr_input_{ref_label}'] = float(snr(noisy, ref))
            row[f'si_sdr_est_{ref_label}'] = float(si_sdr(est, ref))
            row[f'snr_est_{ref_label}'] = float(snr(est, ref))
        for label, _ in TARGETS:
            row[f'si_sdr_delta_{label}'] = row[f'si_sdr_est_{label}'] - row[f'si_sdr_input_{label}']
        rows.append(row)
        audio_seconds += row['seconds']
        if args.save_audio: sf.write(Path(args.save_audio) / name, est, sr)
    paired = [r for r in rows if not any(x in r['file'] for x in EDGE_MARKERS)]
    summary = {'checkpoint': str(args.checkpoint), 'epoch': epoch, 'files': len(rows),
               'paired_files': len(paired), 'audio_seconds': audio_seconds,
               'wall_seconds': time.perf_counter() - t0}
    for label, _ in TARGETS:
        key = f'si_sdr_est_{label}'
        summary[f'paired_mean_si_sdr_{label}'] = float(np.mean([r[key] for r in paired]))
        summary[f'paired_median_si_sdr_{label}'] = float(np.median([r[key] for r in paired]))
    for label, _ in TARGETS:
        summary[f'paired_mean_si_sdr_input_{label}'] = float(np.mean([r[f'si_sdr_input_{label}'] for r in paired]))
        summary[f'paired_mean_si_sdr_delta_{label}'] = float(np.mean([r[f'si_sdr_delta_{label}'] for r in paired]))
    noise_only = [r for r in rows if 'noise_only' in r['file'] or 'silence' in r['file']]
    if noise_only:
        summary['noise_edge_mean_err_rms'] = float(np.mean([r['err_rms_preserve'] for r in noise_only]))
        summary['noise_edge_max_est_peak'] = float(max(r['est_peak'] for r in noise_only))
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w') as f:
        f.write(json.dumps({'summary': summary}, sort_keys=True) + '\n')
        for r in rows: f.write(json.dumps(r, sort_keys=True) + '\n')
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()

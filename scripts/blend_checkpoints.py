#!/usr/bin/env python3
"""Linearly blend two compatible FastEnhancer checkpoints."""
import argparse
from pathlib import Path

import torch


def state(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    return ck, ck.get('model', ck)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('base')
    ap.add_argument('finetuned')
    ap.add_argument('out')
    ap.add_argument('--alpha', type=float, required=True,
                    help='weight of the finetuned checkpoint; 0 keeps base, 1 keeps finetuned')
    args = ap.parse_args()
    if not 0 <= args.alpha <= 1:
        raise ValueError('alpha must be in [0, 1]')
    base_ck, base = state(args.base)
    ft_ck, ft = state(args.finetuned)
    if set(base) != set(ft):
        missing = sorted(set(base) ^ set(ft))
        raise ValueError(f'state keys differ: {missing[:10]}')
    out = dict(ft_ck)
    merged = {}
    for k in ft:
        a, b = base[k], ft[k]
        if torch.is_tensor(a) and torch.is_tensor(b) and a.shape == b.shape and torch.is_floating_point(a):
            merged[k] = a.detach().to(torch.float32).mul_(1 - args.alpha).add_(b.detach().to(torch.float32), alpha=args.alpha).to(a.dtype)
        else:
            merged[k] = b
    out['model'] = merged
    out['blend'] = {'base': str(args.base), 'finetuned': str(args.finetuned), 'alpha': args.alpha}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    print(path)


if __name__ == '__main__':
    main()

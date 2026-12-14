#!/usr/bin/env python3
"""Summarize evaluate_pairs JSONL, including generated edge cases."""
import argparse, json, re
from collections import defaultdict
from pathlib import Path

import numpy as np


def rows(path):
    out=[]
    for i,line in enumerate(open(path)):
        if i: out.append(json.loads(line))
    return out

def mean(rows,k): return float(np.mean([r[k] for r in rows])) if rows else float('nan')
def med(rows,k): return float(np.median([r[k] for r in rows])) if rows else float('nan')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('files',nargs='+'); a=ap.parse_args()
    for fn in a.files:
        rs=rows(fn)
        groups=defaultdict(list)
        for r in rs:
            m=re.search(r'_snr([+-]\d+)',r['file'])
            if m: groups['snr'+m.group(1)].append(r)
            elif any(x in r['file'] for x in ('clean_only','noise_only','silence','pause_mix')):
                key=next(x for x in ('clean_only','noise_only','silence','pause_mix') if x in r['file'])
                groups[key].append(r)
            else: groups['paired'].append(r)
        print(fn)
        print('group,n,mean_in,mean_out,mean_delta,median_delta,mean_err_rms,max_est_peak')
        for g in sorted(groups):
            x=groups[g]
            print(f'{g},{len(x)},{mean(x,"si_sdr_in"):.3f},{mean(x,"si_sdr"):.3f},{mean(x,"si_sdr_delta"):.3f},{med(x,"si_sdr_delta"):.3f},{mean(x,"err_rms"):.6f},{max(r["est_peak"] for r in x):.3f}')

if __name__=='__main__': main()

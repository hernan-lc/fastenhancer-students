"""New v2 mixtures. No generated evaluation pairs or test splits."""
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

FS = 48000
OUT = Path(os.environ.get("FASE_A_DIR", Path.home() / "artifacts/fase-a"))
V9 = Path.home() / "artifacts" / "student-v9-release/medium-speech-v9.pth"
ROOT = Path.home() / "datasets/v2/splits"
END = 2 * FS
N = END + 28800


def rows(kind, split, seconds=0):
    assert split in ("train", "valid") and kind in ("clean", "noise", "rir")
    path = ROOT / "manifests" / kind / (split + ".jsonl")
    data = list(map(json.loads, path.read_text().splitlines()))
    for r in data:
        assert r["split"] == split and r["kind"] == kind and r["sr"] == FS
        assert Path(r["link"]).parts == (split, kind, Path(r["link"]).name)
    return [r for r in data if r["seconds"] >= seconds]


def read(r, start=0, frames=-1):
    x, fs = sf.read(ROOT / r["link"], start=start, frames=frames, dtype="float32")
    assert fs == FS and x.ndim == 1
    return x


def rms(x):
    return float(np.sqrt(np.mean(x.astype(np.float64)**2)))


def active(x):
    power = np.mean(x.reshape(-1, 480)**2, 1)
    return np.repeat(power > power.max() * 10**(-2.5), 480)


def mix(wet, noise, snr, db, *refs):
    mask = active(wet)
    speech = rms(wet[mask])
    if noise is None:
        x = wet
    else:
        x = wet + noise * (speech / max(rms(noise[mask]), 1e-7) * 10**(-snr/20))
    peak = max(np.max(np.abs(z)) for z in (x, wet, *refs))
    gain = min(10**(db/20) / speech, .98 / peak)
    return tuple((z * gain).astype(np.float32) for z in (x, wet, *refs))


def dev(seed, count):
    rng = np.random.default_rng(seed)
    speech = rows("clean", "valid", 2.1)
    noises = rows("noise", "valid", 2.7)
    rooms = rows("rir", "valid")
    rng.shuffle(rooms)
    for i, r in enumerate(rooms[:count]):
        h = read(r)
        p = int(abs(h).argmax())
        while True:
            s = speech[rng.integers(len(speech))]
            start = int(rng.integers(int(FS*s["seconds"])-END))
            v = read(s, start, END)
            if rms(v[-2400:]) > max(.002, rms(v)*.6):
                break
        v[-240:] *= np.linspace(1, 0, 240)
        v = np.pad(v, (0, N-END))
        wet = fftconvolve(v, h)[:N]
        dry = np.roll(v, p)
        while True:
            n = noises[rng.integers(len(noises))]
            offset = int(rng.integers(int(FS*n["seconds"])-N))
            noise = read(n, offset, N)
            if rms(noise) > 1e-5:
                break
        snr = i % 6 * 5 - 5
        db = float(rng.uniform(-23, -13))
        noisy, room, ref = mix(wet, noise, snr, db, dry)
        clean = mix(v, None, snr, db)[0]
        alone = noise * min(.98 / abs(noise).max(), 10**(db/20) / rms(noise))
        meta = dict(i=i, seed=seed, room=r["split_group"], rir=r["link"], p=p,
                    speech=s["link"], noise=n["link"], start=start, offset=offset, snr=snr, db=db)
        yield meta, dict(room=room, mix=noisy, clean=clean, noise=alone, dry=ref)


def rt60(h, r):
    # The simulator recorded the requested RT. AIR lacks per-file RT in v2.
    if "rt60_target=" in r["provenance"]:
        return float(r["provenance"].split("rt60_target=")[1].split(";")[0])
    decay = np.cumsum(h[::-1].astype(float)**2)[::-1]
    db = 10*np.log10(np.maximum(decay / decay[0], 1e-12))
    idx = np.flatnonzero((db < -5) & (db > -25))
    assert len(idx) > 2
    return -60 / np.polyfit(idx/FS, db[idx], 1)[0]


def rts(h, p, rt):
    if rt <= .15:
        return h.copy()
    t = np.maximum(np.arange(len(h)) - p, 0) / FS
    return (h * 10**(-3*t*(1/.15 - 1/rt))).astype(np.float32)


def filters(r):
    h = read(r)
    h /= np.linalg.norm(h)
    p = int(np.argmax(abs(h)))
    rt = rt60(h, r)
    return h, rts(h, p, rt), p, rt


def render(s, filters, start, length):
    h, target, p, _ = filters
    # s starts at or before start - len(h) + 1, or at the file boundary.
    region = slice(start, start+length)
    wet = fftconvolve(s, h)[region]
    short = fftconvolve(s, target)[region]
    dry = np.pad(s, (p, 0))[region]
    return wet, short, dry


class Examples:
    def __init__(self, split, seed, length, dry=False):
        self.seed, self.length, self.dry = seed, length, dry
        self.speech = rows("clean", split, length/FS + .001)
        self.noise = rows("noise", split, length/FS + .001)
        self.rooms = [filters(r) for r in rows("rir", split)]

    def __getitem__(self, index):
        rng = np.random.default_rng([self.seed, index])
        size = self.length

        def sample(bank, history):
            while True:
                r = bank[rng.integers(len(bank))]
                start = int(rng.integers(int(r["seconds"]*FS) - size))
                hist = min(start, history)
                x = read(r, start-hist, size+hist)
                if len(x) == size+hist and rms(x[hist:]) > 1e-5:
                    return x, hist

        u = rng.random()
        room = self.rooms[rng.integers(len(self.rooms))]
        s, hist = sample(self.speech, len(room[0])-1 if u < .85 else 0)
        if u < .85:
            wet, short, dry = render(s, room, hist, size)
        else:
            wet = short = dry = s
        noise = sample(self.noise, 0)[0] if u < .6 or .85 <= u < .95 else None
        x, _, short, dry = mix(wet, noise, rng.uniform(-5, 20), rng.uniform(-35, -15), short, dry)
        return x, dry if self.dry else short

import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from utils import get_hparams
from utils.data import get_dataset_dataloader
from utils.data.ns_on_the_fly import SNRMixer
from wrappers.ns_on_the_fly import ModelWrapper


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/fastenhancer_48khz/t_v2.yaml"
SR = 48000
LENGTH = 4096


class PipelineV2Tests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="fastenhancer-v2-", dir="/tmp")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        random.seed(12)
        torch.manual_seed(12)
        rng = np.random.default_rng(12)
        self.rir = np.zeros(3100, dtype=np.float32)
        self.rir[[7, 30, 3000]] = [0.8, 0.4, 0.2]
        signals = {
            "clean": 0.2 * np.sin(np.arange(LENGTH) * 0.09),
            "noise": rng.uniform(-0.2, 0.2, LENGTH),
            "rir": self.rir,
        }
        for name, signal in signals.items():
            directory = self.root / name
            directory.mkdir()
            sf.write(directory / "signal.wav", signal, SR, subtype="FLOAT")

    def config(self, reverb_prob):
        hps = get_hparams(str(CONFIG))
        hps.data.train.clean_dir = str(self.root / "clean")
        hps.data.train.noise_dir = str(self.root / "noise")
        hps.data.train.rir_dir = str(self.root / "rir")
        hps.data.train.segment_size = LENGTH
        hps.data.reverb_prob = reverb_prob
        return hps

    def assert_batch(self, *waveforms):
        for waveform in waveforms:
            self.assertEqual(waveform.shape, (4, LENGTH))
            self.assertTrue(torch.isfinite(waveform).all())

    def test_dataset_and_wrapper_cpu(self):
        self.check_wrapper("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_dataset_and_wrapper_cuda(self):
        self.check_wrapper("cuda")

    def check_wrapper(self, device):
        hps = self.config(1)
        hps.data.clean_only_prob = 1.0
        hps.data.noise_only_prob = hps.data.silence_prob = 0.0
        hps.data.dynamic_lpf.p_lpf = 1.0
        wrapper = ModelWrapper(hps, device=device)
        _, loader = get_dataset_dataloader(hps, "train", wrapper.keys, rank=0)
        batch = next(iter(loader))
        self.assertEqual(batch["rir"].shape, (4, hps.data.rir_length))
        self.assertEqual(batch["is_reverb"].dtype, torch.bool)
        self.assertTrue(batch["is_reverb"].all())
        target, noisy = wrapper.prepare_train_batch(batch)
        self.assert_batch(target, noisy)
        self.assertGreater(target.abs().max().item(), 0)
        self.assertTrue(torch.equal(target, noisy))

        hps.data.reverb_prob = 0.0
        del hps.data.train.rir_dir
        _, loader = get_dataset_dataloader(hps, "train", ["clean", "noise"], rank=0)
        self.assertEqual(set(next(iter(loader))), {"clean", "noise"})

    def test_reverb_alignment_and_dry_bypass(self):
        hps = self.config(0.5)
        _, loader = get_dataset_dataloader(hps, "train", ["clean", "noise"])
        with patch("utils.data.ns_on_the_fly.random.random", side_effect=[0.1, 0.8, 0.2, 0.9]):
            batch = next(iter(loader))
        clean, noise, rir = batch["clean"], batch["noise"], batch["rir"]
        mask = batch["is_reverb"]
        self.assertEqual(mask.tolist(), [True, False, True, False])
        kwargs = dict(sr=SR, segmental_snr=False, snr_range=[0, 1], noisy_rms_range=[-20, -19])
        mixer = SNRMixer(**kwargs)
        target, effective_noise, noisy = mixer(clean, noise, rir, mask)
        self.assert_batch(target, effective_noise, noisy)
        torch.testing.assert_close(noisy, target + effective_noise)
        dry = mixer(clean, noise)
        for actual, expected in zip((target, effective_noise, noisy), dry):
            self.assertTrue(torch.equal(actual[~mask], expected[~mask]))

        full_speech = torch.from_numpy(np.convolve(clean[0].numpy(), self.rir)[:LENGTH])
        # Shared per-item gain leaves the waveform proportional to the causal convolution.
        gain = target[0].norm() / full_speech.norm()
        torch.testing.assert_close(target[0], full_speech * gain, atol=1e-6, rtol=1e-5)
        self.assertLess(target[0, :7].abs().max().item(), 1e-7)
        early = SNRMixer(**kwargs, reverb={"target": "early"})
        early_target, _, early_noisy = early(clean, noise, rir, mask)
        early_rir = self.rir.copy()
        early_rir[3000] = 0
        expected = torch.from_numpy(np.convolve(clean[0].numpy(), early_rir)[:LENGTH])
        torch.testing.assert_close(early_target[0], expected * gain, atol=1e-6, rtol=1e-5)
        self.assertTrue(torch.equal(early_noisy, noisy))
        self.assertTrue(torch.equal(early_target[~mask], dry[0][~mask]))

    def test_quota_extremes(self):
        hps = self.config(1)
        _, loader = get_dataset_dataloader(hps, "train", ["clean", "noise"])
        batch = next(iter(loader))
        clean, noise, rir, mask = (batch[k] for k in ("clean", "noise", "rir", "is_reverb"))
        for segmental in (True, False):
            for kind in ("clean_only", "noise_only", "silence"):
                with self.subTest(segmental=segmental, quota=kind):
                    mixer = SNRMixer(sr=SR, segmental_snr=segmental,
                                     noisy_rms_range=[-20, -19], **{f"{kind}_prob": 1})
                    target, effective_noise, noisy = mixer(clean, noise, rir, mask)
                    self.assert_batch(target, effective_noise, noisy)
                    if kind == "clean_only":
                        self.assertTrue(torch.equal(noisy, target))
                        self.assertGreater(target.abs().max().item(), 0)
                    if kind in ("clean_only", "silence"):
                        self.assertEqual(effective_noise.count_nonzero().item(), 0)
                    if kind in ("noise_only", "silence"):
                        self.assertEqual(target.count_nonzero().item(), 0)
                        self.assertTrue(torch.equal(noisy, effective_noise))
                    if kind == "noise_only":
                        self.assertGreater(noisy.abs().max().item(), 0)
                        self.assertTrue(torch.equal(noisy, mixer(clean * 0, noise)[2]))

    def test_quota_selection_is_per_example(self):
        clean = torch.ones(4, LENGTH) * 0.1
        noise = torch.ones_like(clean) * -0.05
        mixer = SNRMixer(sr=SR, segmental_snr=False, snr_range=[0, 1],
                         noisy_rms_range=[-20, -19], clean_only_prob=0.1,
                         noise_only_prob=0.1, silence_prob=0.05)
        with patch("torch.rand", return_value=torch.tensor([[0.03], [0.15], [0.23], [0.6]])):
            target, effective_noise, noisy = mixer(clean, noise)
        self.assertTrue(torch.equal(noisy[0], target[0]))
        self.assertTrue(torch.equal(noisy[1], effective_noise[1]))
        self.assertEqual(noisy[2].count_nonzero().item(), 0)
        self.assertGreater(target[3].abs().max().item(), 0)
        self.assertGreater(effective_noise[3].abs().max().item(), 0)
        torch.testing.assert_close(noisy, target + effective_noise)
        with self.assertRaises(ValueError):
            SNRMixer(sr=SR, clean_only_prob=0.8, noise_only_prob=0.3)

    def test_manifest_and_exact_duplicates(self):
        clean = self.root / "clean/signal.wav"
        duplicate = self.root / "noise/copy.WAV"
        duplicate.write_bytes(clean.read_bytes())
        cli = [sys.executable, str(ROOT / "scripts/audio_manifest.py")]
        scan = [*cli, "scan", str(self.root), "--group-depth", "1"]
        output = subprocess.check_output(scan, text=True)
        self.assertEqual(output, subprocess.check_output(scan, text=True))
        rows = {row["path"]: row for row in map(json.loads, output.splitlines())}
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows["clean/signal.wav"]["sample_rate"], SR)
        self.assertEqual(rows["clean/signal.wav"]["channels"], 1)
        self.assertEqual(rows["clean/signal.wav"]["duration_seconds"], LENGTH / SR)
        manifest = self.root / "manifest.jsonl"
        manifest.write_text(output, encoding="utf-8")
        report = json.loads(subprocess.check_output([*cli, "report", str(manifest)], text=True))
        self.assertEqual(report["groups"]["noise"]["files"], 2)
        self.assertAlmostEqual(report["groups"]["noise"]["hours"], 2 * LENGTH / SR / 3600)
        self.assertEqual(len(report["duplicates"]), 1)
        copies = next(iter(report["duplicates"].values()))
        self.assertEqual({copy["path"] for copy in copies}, {"clean/signal.wav", "noise/copy.WAV"})


class SNRBinsTests(unittest.TestCase):
    def test_weighted_bins_are_used(self):
        clean = torch.ones(32, LENGTH) * 0.1
        noise = torch.ones_like(clean) * 0.02
        mixer = SNRMixer(sr=SR, segmental_snr=False, snr_bins=[[-5, 0, 1.0]],
                         noisy_rms_range=[-20, -19])
        target, effective_noise, noisy = mixer(clean, noise)
        self.assertEqual(target.shape, clean.shape)
        self.assertTrue(torch.isfinite(noisy).all())

    def test_invalid_bins_rejected(self):
        with self.assertRaises(ValueError):
            SNRMixer(sr=SR, snr_bins=[[2, 1, 1.0]])
        with self.assertRaises(ValueError):
            SNRMixer(sr=SR, snr_bins=[[0, 1, 0.0]])


if __name__ == "__main__":
    unittest.main()

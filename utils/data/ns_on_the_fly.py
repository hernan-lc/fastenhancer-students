import math
import os
import random
import typing as tp
from pathlib import Path

import torch
from torch import Tensor
import torch.distributed as dist
from torch.utils import data
import librosa
import numpy as np


Scalar = tp.Union[int, float]


def parse_snr_range(snr_range: tp.List[int]) -> tp.List[int]:
    assert len(snr_range) == 2, f"The range of SNR should be [low, high], not {snr_range}."
    assert snr_range[0] <= snr_range[-1], f"The low SNR should not larger than high SNR."

    low, high = snr_range
    snr_list = []
    for i in range(low, high + 1, 1):
        snr_list.append(i)

    return snr_list


def norm_amplitude(y, scalar=None, eps=1e-6):
    if not scalar:
        scalar = np.max(np.abs(y)) + eps

    return y / scalar, scalar


def tailor_dB_FS(y, target_dB_FS=-25, eps=1e-6):
    rms = np.sqrt(np.mean(y ** 2))
    scalar = 10 ** (target_dB_FS / 20) / (rms + eps)
    y *= scalar
    return y, rms, scalar


def is_clipped(y, clipping_threshold=0.999):
    return any(np.abs(y) > clipping_threshold)


def generate_a_filelist_from_a_dir(
    directory: Path,
    ext_list: tp.List[str] = [".wav", ".WAV", ".flac", ".FLAC"],
) -> tp.List[str]:
    filelist = []
    for dirpath, _, files in os.walk(directory, followlinks=True):
        for filename in files:
            if any(filename.endswith(ext) for ext in ext_list):
                file = (Path(dirpath) / filename).relative_to(directory)
                filelist.append(str(file))
    return sorted(filelist)


class NSOnTheFlyDataset(data.Dataset):
    """
    args:
        hp: hyperparameters
        keys (List[str]): [clean|noise|rir|is_reverb]
        mode (str): train|valid|infer|pesq
        batch_size (int): used to sort rir data by length
        verbose (bool): print debug info
    """
    def __init__(self, hp, keys: tp.List[str], textprocessor=None,
                 mode: str = "train", batch_size=1, verbose=False):
        super().__init__()
        self.keys = keys
        self.sr: int = hp.sampling_rate
        silence_length = int(hp.silence_length * self.sr)
        self.silence = np.zeros(silence_length, dtype=np.float32)

        _hp = hp.snr_mixer
        self.segmental_snr: bool = _hp.segmental_snr
        self.rms_window_size = round(_hp.rms_window_size * self.sr)
        self.activity_threshold = 10 ** (_hp.activity_threshold / 20)   # linear scale
        self.target_rms = 10 ** (_hp.dataloader_rms / 20)
        self.clean_activity_threshold = _hp.clean_activity_threshold    # ratio
        self.noise_activity_threshold = _hp.noise_activity_threshold    # ratio

        _hp = hp[mode]
        self.segment_size: int = _hp.segment_size
        self.clean_dir: Path = Path(_hp.clean_dir)
        self.noise_dir: Path = Path(_hp.noise_dir)
        self.length : int = _hp["length"]

        if verbose:
            print(f"Loading clean data from {str(self.clean_dir)}...")
        self.clean_filelist = generate_a_filelist_from_a_dir(self.clean_dir)
        if verbose:
            print(f"Total {len(self.clean_filelist)} files found.")
            print(f"Loading noise data from {str(self.noise_dir)}...")
        self.noise_filelist = generate_a_filelist_from_a_dir(self.noise_dir)
        for key, directory, files in (
            ("clean", self.clean_dir, self.clean_filelist),
            ("noise", self.noise_dir, self.noise_filelist),
        ):
            if key in self.keys and not files:
                raise ValueError(f"No WAV/FLAC files found in {directory}")
        if verbose:
            print(f"Total {len(self.noise_filelist)} files found.")

        # RIR related
        self.rir_length = 0
        self.empty_rir: np.ndarray = np.array([], dtype=np.float32)
        self.rir_filelist: tp.List[str] = []
        reverb_prob = getattr(hp, "reverb_prob", 0.0)
        if not 0 <= reverb_prob <= 1:
            raise ValueError("reverb_prob must be in [0, 1]")
        self.reverb_prob = reverb_prob if mode == "train" else 0.0
        if self.reverb_prob > 0:
            self.keys = list(dict.fromkeys([*keys, "rir", "is_reverb"]))
            self.rir_length: int = hp.rir_length
            if self.rir_length < 1:
                raise ValueError("rir_length must be positive")
            self.empty_rir = np.zeros(self.rir_length, dtype=np.float32)
            self.empty_rir[0] = 1.0
            self.rir_dir = Path(_hp.rir_dir)
            self.rir_filelist = generate_a_filelist_from_a_dir(self.rir_dir)
            if not self.rir_filelist:
                raise ValueError(f"No WAV/FLAC RIR files found in {self.rir_dir}")

        if dist.is_initialized():
            # shuffle noise & rir so that each process will not load the same file
            rng = random.Random(dist.get_rank())
            rng.shuffle(self.noise_filelist)
            rng.shuffle(self.rir_filelist)

    def __len__(self):
        return self.length

    def rms(self, wav: np.ndarray, ratio_of_activity_threshold) -> float:
        if not self.segmental_snr or len(wav) < self.rms_window_size:
            return np.sqrt(np.square(wav).mean()).item()

        # calculate rms for active segments only.
        num_seg = len(wav) // self.rms_window_size
        wav_len = num_seg * self.rms_window_size
        wav = wav[:wav_len].reshape((-1, self.rms_window_size))

        seg_rms = np.sqrt(np.square(wav).mean(1))       # [T']
        active = seg_rms > self.activity_threshold      # [T']
        active_sum = active.sum()
        if active_sum < ratio_of_activity_threshold * num_seg:
            return 0.0
        if active_sum == 0:
            return float("inf")     # no active segment -> zero-out.
        active_seg_rms = (seg_rms * active).sum() / active_sum
        return active_seg_rms.item()

    def normalize(self, wav: np.ndarray, rms: float) -> np.ndarray:
        return wav * (self.target_rms / (rms + 1e-12))

    def gen_audio(
        self,
        base_dir: Path,
        filelists: tp.List[str],
        ratio_of_activity_threshold: float,
    ) -> tp.Tuple[np.ndarray, tp.List[str]]:
        audio_list = []
        filenames = []
        remaining_length = self.segment_size

        while remaining_length > 0:
            file = random.choice(filelists)
            full_path = str(base_dir / file)
            audio = librosa.load(full_path, sr=self.sr)[0]
            filenames.append(file)

            audio_rms = self.rms(audio, ratio_of_activity_threshold)
            if audio_rms == 0.0:
                continue
            audio = self.normalize(audio, audio_rms)
            audio_len = len(audio)
            if remaining_length > audio_len:
                # audio_rms = self.rms(audio)
                # audio = self.normalize(audio, audio_rms)
                remaining_length -= audio_len
                silence_len = min(remaining_length, len(self.silence))
                audio_list.extend([audio, self.silence[:silence_len]])
                remaining_length -= silence_len
            else:
                # 0 <= start_idx <= audio_len - remaining_length
                start_idx = random.randint(0, audio_len - remaining_length)
                audio = audio[start_idx:start_idx + remaining_length]
                # audio_rms = self.rms(audio)
                # audio = self.normalize(audio, audio_rms)
                audio_list.append(audio)
                remaining_length = 0

        return torch.from_numpy(np.concatenate(audio_list)), filenames

    def shuffle(self, seed: int) -> None:
        random.Random(seed).shuffle(self.clean_filelist)
        random.Random(seed).shuffle(self.noise_filelist)

    def __getitem__(self, idx: int) -> tp.Dict[str, tp.Any]:
        data = {}

        if "clean" in self.keys:
            data["clean"], clean_filenames = self.gen_audio(
                self.clean_dir,
                self.clean_filelist,
                self.clean_activity_threshold
            )

        if "noise" in self.keys:
            data["noise"], noise_filenames = self.gen_audio(
                self.noise_dir,
                self.noise_filelist,
                self.noise_activity_threshold
            )

        use_reverb = False
        if "rir" in self.keys:
            use_reverb = self.reverb_prob > 0 and random.random() < self.reverb_prob
            if use_reverb:
                file = random.choice(self.rir_filelist)
                full_path = self.rir_dir / file
                rir = librosa.load(full_path, sr=self.sr)[0]
                rir_len = len(rir)
                if not np.isfinite(rir).all() or not np.any(rir):
                    raise ValueError(f"Invalid or silent RIR: {full_path}")
                if rir_len < self.rir_length:
                    rir = np.pad(rir, (0, self.rir_length - rir_len))
                elif rir_len > self.rir_length:
                    raise ValueError(f"RIR {full_path} has {rir_len} samples, exceeds rir_length={self.rir_length}")
            else:
                rir = self.empty_rir
            data["rir"] = torch.from_numpy(rir)

        if "is_reverb" in self.keys:
            data["is_reverb"] = use_reverb

        if "filename" in self.keys:
            data["filename"] = dict(clean=clean_filenames, noise=noise_filenames)
            if use_reverb:
                data["filename"]["rir"] = file

        return data


class SNRMixer(torch.nn.Module):
    """Mix clean & noise with a given SNR parameters.
    args:
        segmental_snr: If True, SNR is calculated using active segments only.
                     If False, SNR is calculated using the whole audio.
        snr_range: [snr_low, snr_high] in dB.
        output_dbFS_range: [dbFS_low, dbFS_high] in dB, where dbFS = max(abs(out)).
        sr: sampling rate
        energy_threshold: threshold (dB) below which a segment is considered silent.
        window_size: window size (sec) of a segment. Used only when segmental_snr = True.
        clipping_threshold: threshold for clipping.
    """
    def __init__(
        self,
        sr: int,
        segmental_snr: bool = True,
        activity_threshold: Scalar = -50,
        rms_window_size: float = 0.1,
        dataloader_rms: int = -25,
        snr_range: tp.List[int] = [-5, 20],
        noisy_rms_range: tp.List[int] = [-35, -15],
        clean_activity_threshold: float = 0.5,
        noise_activity_threshold: float = 0.0,
        clipping_threshold: float = 1.0 - torch.finfo(torch.float32).eps,
        clean_only_prob: float = 0.0,
        noise_only_prob: float = 0.0,
        silence_prob: float = 0.0,
        snr_bins: tp.Optional[tp.Sequence[tp.Sequence[Scalar]]] = None,
        reverb: tp.Optional[tp.Mapping[str, tp.Any]] = None,
    ):
        super().__init__()
        self.segmental_snr = segmental_snr
        self.snr_range = list(snr_range)
        self.noisy_rms_range = list(noisy_rms_range)
        self.snr_bins = None
        if snr_bins is not None:
            bins = [(float(x[0]), float(x[1]), float(x[2])) for x in snr_bins]
            if not bins or any(lo > hi or weight < 0 for lo, hi, weight in bins) or sum(x[2] for x in bins) <= 0:
                raise ValueError("snr_bins must contain [low, high, positive_weight] entries")
            self.snr_bins = bins
        self.sr = sr
        self.activity_threshold = 10 ** (activity_threshold / 20)   # linear scale
        self.window_size = int(sr * rms_window_size)                # samples
        self.clipping_threshold = clipping_threshold
        self.rms_dataloader = 10 ** (dataloader_rms / 20)           # linear scale
        self.clean_activity_threshold = clean_activity_threshold    # ratio
        self.noise_activity_threshold = noise_activity_threshold    # ratio
        probs = (clean_only_prob, noise_only_prob, silence_prob)
        if not all(0 <= prob <= 1 for prob in probs) or math.fsum(probs) > 1:
            raise ValueError("Example probabilities must be in [0, 1] and sum to <= 1")
        self.clean_only_prob = clean_only_prob
        self.noise_only_end = math.fsum(probs[:2])
        self.silence_end = math.fsum(probs)

        reverb = reverb or {}
        self.reverb_target = reverb.get("target", "preserve")
        if self.reverb_target not in ("preserve", "early"):
            raise ValueError("reverb.target must be preserve or early")
        early_ms = reverb.get("early_ms", 50.0)
        if not math.isfinite(early_ms) or early_ms <= 0:
            raise ValueError("reverb.early_ms must be finite and positive")
        self.early_samples = max(1, round(sr * early_ms / 1000))

    def scaling_while_avoiding_clipping(
        self,
        scale: Tensor,
        clean: Tensor,
        noise: Tensor,
        noisy: Tensor
    ) -> tp.Tuple[Tensor, Tensor, Tensor]:
        max_abs = torch.cat(
            [x.abs().max(1, keepdim=True)[0] for x in (clean, noise, noisy)],
            dim=1
        ).max(dim=1, keepdim=True)[0]   # [B, 1]
        scale = scale.clamp(max=self.clipping_threshold / max_abs)
        return clean * scale, noise * scale, noisy * scale

    def active_rms(self, wav: Tensor) -> tp.Tuple[Tensor, Tensor]:
        batch_size = wav.size(0)
        num_seg = wav.size(1) // self.window_size
        if num_seg == 0:
            rms = wav.square().mean(1, keepdim=True).sqrt()
            return rms, rms > self.activity_threshold
        wav_len = num_seg * self.window_size
        wav = wav[:, :wav_len].reshape((batch_size, -1, self.window_size))

        rms = wav.square().mean(2).sqrt()       # [B, T']
        active = rms > self.activity_threshold  # [B, T']
        num_active = active.sum(1)              # [B]
        active_rms = (active * rms).sum(1) / num_active.clamp(min=1e-5)   # [B]
        mask = num_active >= (self.clean_activity_threshold * num_seg)
        return active_rms.view(-1, 1), mask.view(-1, 1)  # [B, 1]

    def segmental_mix(
        self,
        clean: Tensor,
        noise: Tensor,
        snr: Tensor,
        rms_target: Tensor,
        target: tp.Optional[Tensor] = None,
    ) -> tp.Tuple[Tensor, Tensor, Tensor]:
        """ clean, noise: [B, T]
        Mix clean & noise with a given SNR.
        We assume that clean and noise is already normalized to
        self.rms_dataloader during dataset loading.
        However, clean may be convolved with RIR, so the rms may be
        different to self.rms_dataloader.
        """
        rms_clean, mask = self.active_rms(clean)
        scale = rms_clean / self.rms_dataloader * torch.pow(10.0, -snr / 20)
        mixed_noise = torch.where(mask, noise * scale, noise)
        return self._finish_mix(clean, noise, mixed_noise, rms_target, target)

    def mix(
        self,
        clean: Tensor,
        noise: Tensor,
        snr: Tensor,
        rms_target: Tensor,
        target: tp.Optional[Tensor] = None,
    ) -> tp.Tuple[Tensor, Tensor, Tensor]:
        rms_clean = clean.square().mean(1, keepdim=True).sqrt()
        scale = rms_clean / self.rms_dataloader * torch.pow(10.0, -snr / 20)
        return self._finish_mix(clean, noise, noise * scale, rms_target, target)

    def _finish_mix(
        self, speech: Tensor, noise: Tensor, mixed_noise: Tensor, rms_target: int,
        target: tp.Optional[Tensor],
    ) -> tp.Tuple[Tensor, Tensor, Tensor]:
        target = speech if target is None else target
        if self.silence_end > 0:
            draw = getattr(self, "case_draw", None)
            if draw is None:
                draw = torch.rand((speech.size(0), 1), device=speech.device)
            clean_only = draw < self.clean_only_prob
            noise_only = (draw >= self.clean_only_prob) & (draw < self.noise_only_end)
            silence = (draw >= self.noise_only_end) & (draw < self.silence_end)
            speech = speech.masked_fill(noise_only | silence, 0)
            target = target.masked_fill(noise_only | silence, 0)
            # Use the original noise level for noise-only before applying the
            # same output gain policy as every other example type.
            mixed_noise = torch.where(noise_only, noise, mixed_noise)
            mixed_noise = mixed_noise.masked_fill(clean_only | silence, 0)

        noisy = speech + mixed_noise
        rms_noisy = noisy.square().mean(1, keepdim=True).sqrt()
        scale = torch.pow(10.0, rms_target / 20) / rms_noisy.clamp(min=self.activity_threshold)
        return self.scaling_while_avoiding_clipping(scale, target, mixed_noise, noisy)

    def forward(
        self,
        clean: Tensor,
        noise: Tensor,
        rir: tp.Optional[Tensor] = None,
        is_reverb: tp.Optional[Tensor] = None,
    ) -> tp.Tuple[Tensor, Tensor, Tensor]:
        """Return target, effective noise and input, each of shape [B, T]."""
        speech = clean
        target = None
        if rir is not None and rir.size(-1) > 0:
            if is_reverb is not None:
                is_reverb = is_reverb.reshape(-1, 1)

            # Linear causal convolution. Keep the first T samples so any
            # direct-path delay encoded in the RIR is retained in both signals.
            length = clean.size(-1)
            fft_size = 1 << (length + rir.size(-1) - 2).bit_length()
            clean_fft = torch.fft.rfft(clean, n=fft_size)
            speech = torch.fft.irfft(clean_fft * torch.fft.rfft(rir, n=fft_size), n=fft_size)[..., :length]
            if is_reverb is not None:
                speech = torch.where(is_reverb, speech, clean)

            if self.reverb_target == "early":
                peak = rir.abs().argmax(dim=-1, keepdim=True)
                samples = torch.arange(rir.size(-1), device=rir.device)
                early_rir = rir.masked_fill(samples >= peak + self.early_samples, 0)
                early_fft = clean_fft * torch.fft.rfft(early_rir, n=fft_size)
                target = torch.fft.irfft(early_fft, n=fft_size)[..., :length]
                if is_reverb is not None:
                    target = torch.where(is_reverb, target, clean)

        batch_size = speech.size(0)
        if self.snr_bins is not None:
            bins = random.choices(self.snr_bins, weights=[x[2] for x in self.snr_bins], k=batch_size)
            snr_values = [random.uniform(lo, hi) for lo, hi, _ in bins]
        else:
            snr_values = [random.choice(range(*self.snr_range)) for _ in range(batch_size)]
        rms_values = [random.choice(range(*self.noisy_rms_range)) for _ in range(batch_size)]
        self.last_snr = snr_values
        snr = torch.tensor(snr_values, dtype=speech.dtype, device=speech.device).view(-1, 1)
        rms_noisy = torch.tensor(rms_values, dtype=speech.dtype, device=speech.device).view(-1, 1)
        if self.segmental_snr:
            return self.segmental_mix(speech, noise, snr, rms_noisy, target)
        else:
            return self.mix(speech, noise, snr, rms_noisy, target)


if __name__ == "__main__":
    from utils import HParams
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    hp = HParams(
        dataset='NSOnTheFlyDataset',
        train=HParams(
            clean_dir='/home/shahn/Datasets/DNS-Challenge4/datasets_24khz/clean',
            noise_dir='/home/shahn/Datasets/DNS-Challenge4/datasets_24khz/noise',
            segment_size=48000,
            length=16384,
        ),
        sampling_rate=24000,
        reverb_prob=0.0,
        rir_length=1,
        silence_length=0.2,
        snr_mixer=HParams(
            segmental_snr=True,
            rms_window_size=0.1,
            activity_threshold=-60,
            dataloader_rms=-25,
            snr_range=[-5, 20],
            noisy_rms_range=[-35, -15],
            voice_contained=0.3,
        ),
    )
    dataset = NSOnTheFlyDataset(hp, keys=['clean', 'noise'], verbose=True)
    dataloader = DataLoader(dataset, batch_size=20, shuffle=False, num_workers=0)
    print(len(dataset), len(dataloader))
    mixer = SNRMixer(sr=hp["sampling_rate"], **hp["snr_mixer"])
    for i, batch in enumerate(tqdm(dataloader)):
        clean = batch['clean']
        noise = batch['noise']
        rir = batch.get('rir', None)
        clean, noise, noisy = mixer(clean, noise, rir)
        print(clean.shape, noise.shape, noisy.shape)
        if i == 1:
            break

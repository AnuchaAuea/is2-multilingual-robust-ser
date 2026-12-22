"""Acoustic and telephony degradation transforms for robust SER training and evaluation."""

from __future__ import annotations

import hashlib
import re
import wave
from pathlib import Path
from typing import Any

import numpy as np

from ser.audio.preprocess import resample_waveform, to_mono

_NOISE_COND_RE = re.compile(r"^noise_(-?\d+(?:\.\d+)?)db$", flags=re.IGNORECASE)


def derive_condition_seed(base_seed: int, utterance_id: str, condition: str) -> int:
    """Return a deterministic 32-bit integer seed for an (utterance_id, condition) pair."""
    digest = hashlib.sha256(f"{base_seed}:{utterance_id}:{condition}".encode()).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def load_wav_mono(path: str | Path, target_sr: int = 16000) -> np.ndarray:
    """Load an uncompressed PCM WAV file using stdlib ``wave`` and resample to ``target_sr``."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        orig_sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((raw_u8.shape[0], 4), dtype=np.uint8)
        padded[:, 1:4] = raw_u8
        data = padded.view("<i4").ravel().astype(np.float32) / 2147483648.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes in {path}")

    if n_channels > 1:
        data = data.reshape(-1, n_channels)
    return resample_waveform(to_mono(data), orig_sr=orig_sr, target_sr=target_sr)


def save_wav_pcm16(path: str | Path, waveform: np.ndarray, sample_rate: int = 16000) -> None:
    """Save a 1D float waveform in ``[-1, 1]`` to a 16-bit PCM mono WAV file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(to_mono(waveform), -1.0, 1.0)
    pcm = (arr * 32767.0).astype(np.int16)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def generate_pink_noise(length: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Synthesize 1/f pink noise via spectral shaping for deterministic offline fallback."""
    if length <= 0:
        return np.zeros(0, dtype=np.float32)
    gen = rng if rng is not None else np.random.default_rng()
    white = gen.standard_normal(length)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(length)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    pink = np.fft.irfft(spec * scale, n=length)
    rms = float(np.sqrt(np.mean(np.square(pink))))
    if rms > 1e-8:
        pink = pink / rms
    return pink.astype(np.float32)


def generate_synthetic_rir(
    sample_rate: int = 16000,
    rt60_sec: float = 0.4,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a synthetic exponential-decay room impulse response (Schroeder model)."""
    gen = rng if rng is not None else np.random.default_rng()
    n_samples = max(64, int(round(sample_rate * max(0.15, rt60_sec))))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)
    # exp(-ln(1000) * t / rt60) reaches -60 dB at t == rt60_sec
    decay = np.exp(-6.907755278982137 * t / max(0.05, rt60_sec))
    tail = gen.standard_normal(n_samples) * decay * 0.25
    rir = tail
    rir[0] = 1.0  # direct sound impulse
    norm = float(np.sqrt(np.sum(np.square(rir))))
    if norm > 1e-8:
        rir = rir / norm
    return rir.astype(np.float32)


def add_noise_snr(
    waveform: np.ndarray,
    snr_db: float,
    noise_waveform: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Mix background noise into ``waveform`` calibrated to exact target ``snr_db``."""
    arr = to_mono(waveform).astype(np.float64)
    n = arr.shape[0]
    if n == 0:
        return arr.astype(np.float32)

    sig_power = float(np.mean(np.square(arr)))
    if sig_power < 1e-12:
        return arr.astype(np.float32)

    gen = rng if rng is not None else np.random.default_rng()
    if noise_waveform is not None and noise_waveform.size > 0:
        noise = to_mono(noise_waveform).astype(np.float64)
        if noise.shape[0] < n:
            reps = int(np.ceil(n / noise.shape[0]))
            noise = np.tile(noise, reps)[:n]
        elif noise.shape[0] > n:
            start = int(gen.integers(0, noise.shape[0] - n + 1))
            noise = noise[start : start + n]
    else:
        noise = generate_pink_noise(n, rng=gen).astype(np.float64)

    noise_power = float(np.mean(np.square(noise)))
    if noise_power < 1e-12:
        return arr.astype(np.float32)

    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scale = np.sqrt(target_noise_power / noise_power)
    mixed = arr + noise * scale
    return mixed.astype(np.float32)


def apply_reverb(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    rir_waveform: np.ndarray | None = None,
    rt60_sec: float = 0.4,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Convolve ``waveform`` with a real or synthetic RIR while preserving length and RMS."""
    arr = to_mono(waveform).astype(np.float64)
    n = arr.shape[0]
    if n == 0:
        return arr.astype(np.float32)

    rir = (
        to_mono(rir_waveform).astype(np.float64)
        if rir_waveform is not None and rir_waveform.size > 0
        else generate_synthetic_rir(sample_rate=sample_rate, rt60_sec=rt60_sec, rng=rng).astype(
            np.float64
        )
    )
    peak_idx = int(np.argmax(np.abs(rir)))
    n_fft = 1 << int(np.ceil(np.log2(max(2, n + rir.shape[0] - 1))))
    conv = np.fft.irfft(np.fft.rfft(arr, n=n_fft) * np.fft.rfft(rir, n=n_fft), n=n_fft)
    aligned = conv[peak_idx : peak_idx + n]
    if aligned.shape[0] < n:
        aligned = np.pad(aligned, (0, n - aligned.shape[0]))

    in_rms = float(np.sqrt(np.mean(np.square(arr))))
    out_rms = float(np.sqrt(np.mean(np.square(aligned))))
    if in_rms > 1e-8 and out_rms > 1e-8:
        aligned = aligned * (in_rms / out_rms)
    return aligned.astype(np.float32)


def _fft_bandpass(
    waveform: np.ndarray,
    sample_rate: int,
    low_hz: float,
    high_hz: float,
) -> np.ndarray:
    n = waveform.shape[0]
    if n == 0:
        return waveform
    spec = np.fft.rfft(waveform.astype(np.float64))
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))
    # Smooth cosine-tapered passband to avoid sharp ringing artifacts
    taper = 40.0
    mask = np.zeros_like(freqs)
    in_pass = (freqs >= low_hz) & (freqs <= high_hz)
    mask[in_pass] = 1.0
    low_edge = (freqs >= max(0.0, low_hz - taper)) & (freqs < low_hz)
    if np.any(low_edge):
        mask[low_edge] = 0.5 * (1.0 + np.cos(np.pi * (low_hz - freqs[low_edge]) / taper))
    high_edge = (freqs > high_hz) & (freqs <= high_hz + taper)
    if np.any(high_edge):
        mask[high_edge] = 0.5 * (1.0 + np.cos(np.pi * (freqs[high_edge] - high_hz) / taper))
    filtered = np.fft.irfft(spec * mask, n=n)
    return filtered.astype(np.float32)


def _g711_ulaw_quantize(waveform: np.ndarray, mu: float = 255.0) -> np.ndarray:
    """Apply ITU-T G.711 mu-law 8-bit companding quantization."""
    arr = np.clip(waveform.astype(np.float64), -1.0, 1.0)
    compressed = np.sign(arr) * np.log1p(mu * np.abs(arr)) / np.log1p(mu)
    quantized = np.round(compressed * 127.0) / 127.0
    expanded = np.sign(quantized) * (np.power(1.0 + mu, np.abs(quantized)) - 1.0) / mu
    return expanded.astype(np.float32)


def apply_telephony(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    target_sr: int = 8000,
    bandpass_hz: tuple[float, float] = (300.0, 3400.0),
    codec: str = "g711_ulaw",
) -> np.ndarray:
    """Simulate narrowband telephony channel: bandpass -> 8 kHz -> codec -> resample back."""
    arr = to_mono(waveform)
    n_orig = arr.shape[0]
    if n_orig == 0:
        return arr

    low_hz, high_hz = float(bandpass_hz[0]), float(bandpass_hz[1])
    filtered = _fft_bandpass(arr, sample_rate=sample_rate, low_hz=low_hz, high_hz=high_hz)
    narrow = resample_waveform(filtered, orig_sr=sample_rate, target_sr=int(target_sr))

    codec_norm = str(codec or "g711_ulaw").strip().lower()
    if codec_norm in ("g711_ulaw", "ulaw", "mu-law"):
        narrow = _g711_ulaw_quantize(narrow)
    elif codec_norm in ("amr_nb", "narrowband"):
        # Approximate AMR-NB quantization coarseness (6-bit companded)
        narrow = _g711_ulaw_quantize(narrow, mu=127.0)

    restored = resample_waveform(narrow, orig_sr=int(target_sr), target_sr=sample_rate)
    if restored.shape[0] > n_orig:
        restored = restored[:n_orig]
    elif restored.shape[0] < n_orig:
        restored = np.pad(restored, (0, n_orig - restored.shape[0]))
    return restored.astype(np.float32)


def apply_channel_eq(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    max_tilt_db: float = 6.0,
    max_bell_db: float = 4.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply random spectral tilt + mid-band bell EQ to randomize microphone frequency response."""
    arr = to_mono(waveform).astype(np.float64)
    n = arr.shape[0]
    if n == 0:
        return arr.astype(np.float32)

    gen = rng if rng is not None else np.random.default_rng()
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))
    nyq = max(100.0, float(sample_rate) * 0.5)

    # Smooth log-frequency spectral tilt in [-max_tilt_db, +max_tilt_db]
    log_f = np.log2(np.clip(freqs, 80.0, nyq))
    log_norm = (log_f - np.log2(80.0)) / max(1e-6, np.log2(nyq) - np.log2(80.0))
    tilt_db = float(gen.uniform(-abs(max_tilt_db), abs(max_tilt_db)))
    gain_db = tilt_db * (log_norm - 0.5)

    # Mild Gaussian bell peak/notch around a random speech formant frequency
    if max_bell_db > 0.0:
        center_hz = float(gen.uniform(400.0, min(3200.0, nyq * 0.8)))
        bell_db = float(gen.uniform(-abs(max_bell_db), abs(max_bell_db)))
        sigma_oct = float(gen.uniform(0.4, 1.0))
        dist_oct = np.log2(np.clip(freqs, 40.0, nyq) / center_hz)
        gain_db = gain_db + bell_db * np.exp(-0.5 * (dist_oct / sigma_oct) ** 2)

    gain_lin = np.power(10.0, gain_db / 20.0)
    spec = np.fft.rfft(arr)
    shaped = np.fft.irfft(spec * gain_lin, n=n)

    in_rms = float(np.sqrt(np.mean(np.square(arr))))
    out_rms = float(np.sqrt(np.mean(np.square(shaped))))
    if in_rms > 1e-8 and out_rms > 1e-8:
        shaped = shaped * (in_rms / out_rms)
    return shaped.astype(np.float32)


def _discover_wav_files(
    directory: str | Path | None,
    exclude_subdirs: tuple[str, ...] = (),
) -> list[Path]:
    if not directory:
        return []
    root = Path(directory)
    if not root.is_dir():
        return []
    excluded = {s.lower() for s in exclude_subdirs}
    results: list[Path] = []
    for p in sorted(root.rglob("*.wav")):
        if not p.is_file():
            continue
        if excluded:
            rel_parts = {part.lower() for part in p.relative_to(root).parts[:-1]}
            if rel_parts & excluded:
                continue
        results.append(p)
    return results


def resolve_split_asset_files(
    section_cfg: dict[str, Any] | None,
    split: str,
    fallback_key: str,
) -> list[Path]:
    """Discover WAV assets for a disjoint ``train`` or ``eval`` split without leakage.

    Lookup order:
      1. Explicit split key (e.g. ``train_noise_dir`` / ``eval_noise_dir``).
      2. ``<fallback_dir>/<split>`` subdirectory if it exists.
      3. ``<fallback_dir>`` excluding sibling ``train``/``eval`` subdirectories.
    """
    cfg = section_cfg or {}
    split_norm = str(split).strip().lower()
    split_key = f"{split_norm}_{fallback_key}"
    explicit = cfg.get(split_key)
    if explicit:
        files = _discover_wav_files(explicit)
        if files:
            return files

    fallback_dir = cfg.get(fallback_key)
    if fallback_dir:
        split_subdir = Path(fallback_dir) / split_norm
        sub_files = _discover_wav_files(split_subdir)
        if sub_files:
            return sub_files
        # Only fall back to top-level / non-split WAVs so train and eval never leak
        return _discover_wav_files(fallback_dir, exclude_subdirs=("train", "eval"))

    return []


def apply_condition(
    waveform: np.ndarray,
    sample_rate: int,
    condition: str,
    aug_cfg: dict[str, Any] | None = None,
    seed: int = 42,
    noise_files: list[Path] | None = None,
    rir_files: list[Path] | None = None,
) -> np.ndarray:
    """Deterministically render a named acoustic/telephony evaluation condition."""
    arr = to_mono(waveform)
    cond = str(condition or "clean").strip().lower()
    if cond == "clean":
        return arr.astype(np.float32, copy=True)

    cfg = aug_cfg or {}
    rng = np.random.default_rng(int(seed))

    noise_match = _NOISE_COND_RE.match(cond)
    if noise_match:
        snr_db = float(noise_match.group(1))
        files = (
            noise_files
            if noise_files is not None
            else resolve_split_asset_files(cfg.get("noise"), split="eval", fallback_key="noise_dir")
        )
        noise_wav = None
        if files:
            chosen = files[int(rng.integers(0, len(files)))]
            noise_wav = load_wav_mono(chosen, target_sr=sample_rate)
        return add_noise_snr(arr, snr_db=snr_db, noise_waveform=noise_wav, rng=rng)

    if cond == "reverb":
        reverb_cfg = cfg.get("reverb") or {}
        files = (
            rir_files
            if rir_files is not None
            else resolve_split_asset_files(reverb_cfg, split="eval", fallback_key="rir_dir")
        )
        rir_wav = None
        if files:
            chosen = files[int(rng.integers(0, len(files)))]
            rir_wav = load_wav_mono(chosen, target_sr=sample_rate)
        rt60 = float(rng.uniform(0.25, 0.7))
        return apply_reverb(
            arr, sample_rate=sample_rate, rir_waveform=rir_wav, rt60_sec=rt60, rng=rng
        )

    if cond.startswith("telephony"):
        tel_cfg = cfg.get("telephony") or {}
        target_sr = int(tel_cfg.get("target_sample_rate", 8000))
        bp = tel_cfg.get("bandpass_hz") or [300, 3400]
        codecs = tel_cfg.get("codecs") or ["g711_ulaw"]
        codec = str(codecs[int(rng.integers(0, len(codecs)))])
        return apply_telephony(
            arr,
            sample_rate=sample_rate,
            target_sr=target_sr,
            bandpass_hz=(float(bp[0]), float(bp[1])),
            codec=codec,
        )

    raise ValueError(f"Unknown evaluation condition: {condition!r}")


class TrainAugmenter:
    """Online stochastic acoustic/channel augmentation pipeline for the ``train`` split only."""

    def __init__(self, aug_cfg: dict[str, Any] | None = None) -> None:
        self.cfg = aug_cfg or {}
        self.enabled = bool(self.cfg.get("enabled", True))
        self.mode = str(self.cfg.get("mode", "single")).strip().lower()
        if self.mode not in ("single", "compose"):
            raise ValueError(f"augmentation.mode must be 'single' or 'compose', got {self.mode!r}")
        self.apply_prob = float(self.cfg.get("apply_prob", 0.7))
        self.noise_cfg = self.cfg.get("noise") or {}
        self.reverb_cfg = self.cfg.get("reverb") or {}
        self.telephony_cfg = self.cfg.get("telephony") or {}
        self.channel_eq_cfg = self.cfg.get("channel_eq") or {}
        self.noise_files = resolve_split_asset_files(
            self.noise_cfg, split="train", fallback_key="noise_dir"
        )
        self.rir_files = resolve_split_asset_files(
            self.reverb_cfg, split="train", fallback_key="rir_dir"
        )

    def _eq(self, out: np.ndarray, sample_rate: int, gen: np.random.Generator) -> np.ndarray:
        return apply_channel_eq(
            out,
            sample_rate=sample_rate,
            max_tilt_db=float(self.channel_eq_cfg.get("max_tilt_db", 6.0)),
            max_bell_db=float(self.channel_eq_cfg.get("max_bell_db", 4.0)),
            rng=gen,
        )

    def _noise(
        self, out: np.ndarray, snr_db: float, sample_rate: int, gen: np.random.Generator
    ) -> np.ndarray:
        noise_wav = None
        if self.noise_files:
            chosen = self.noise_files[int(gen.integers(0, len(self.noise_files)))]
            noise_wav = load_wav_mono(chosen, target_sr=sample_rate)
        return add_noise_snr(out, snr_db=snr_db, noise_waveform=noise_wav, rng=gen)

    def _reverb(self, out: np.ndarray, sample_rate: int, gen: np.random.Generator) -> np.ndarray:
        rir_wav = None
        if self.rir_files:
            chosen = self.rir_files[int(gen.integers(0, len(self.rir_files)))]
            rir_wav = load_wav_mono(chosen, target_sr=sample_rate)
        rt60 = float(gen.uniform(0.2, 0.7))
        return apply_reverb(
            out, sample_rate=sample_rate, rir_waveform=rir_wav, rt60_sec=rt60, rng=gen
        )

    def _telephony(
        self, out: np.ndarray, sample_rate: int, gen: np.random.Generator
    ) -> np.ndarray:
        target_sr = int(self.telephony_cfg.get("target_sample_rate", 8000))
        bp = self.telephony_cfg.get("bandpass_hz") or [300, 3400]
        codecs = self.telephony_cfg.get("codecs") or ["g711_ulaw"]
        codec = str(codecs[int(gen.integers(0, len(codecs)))])
        return apply_telephony(
            out,
            sample_rate=sample_rate,
            target_sr=target_sr,
            bandpass_hz=(float(bp[0]), float(bp[1])),
            codec=codec,
        )

    def _compose(
        self, out: np.ndarray, sample_rate: int, gen: np.random.Generator
    ) -> np.ndarray:
        """Stack effects in physical order: room -> background noise -> microphone -> phone."""
        if float(gen.random()) < float(self.cfg.get("clean_prob", 0.25)):
            return out

        def fires(section: dict[str, Any]) -> bool:
            return bool(section.get("enabled", False)) and float(gen.random()) < float(
                section.get("prob", 0.5)
            )

        if fires(self.reverb_cfg):
            out = self._reverb(out, sample_rate, gen)
        if fires(self.noise_cfg):
            low, high = self.noise_cfg.get("snr_range_db") or (0.0, 20.0)
            out = self._noise(out, float(gen.uniform(float(low), float(high))), sample_rate, gen)
        if fires(self.channel_eq_cfg):
            out = self._eq(out, sample_rate, gen)
        if fires(self.telephony_cfg):
            out = self._telephony(out, sample_rate, gen)
        return out

    def __call__(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16000,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        arr = to_mono(waveform)
        if not self.enabled or arr.size == 0:
            return arr.astype(np.float32, copy=True)

        gen = rng if rng is not None else np.random.default_rng()
        out = arr.astype(np.float32, copy=True)

        if self.mode == "compose":
            return self._compose(out, sample_rate, gen)

        # Optional microphone/channel EQ randomization (breaks studio/corpus channel shortcuts)
        if bool(self.channel_eq_cfg.get("enabled", False)):
            if float(gen.random()) <= float(self.channel_eq_cfg.get("prob", 0.4)):
                out = self._eq(out, sample_rate, gen)

        if float(gen.random()) > self.apply_prob:
            return out

        active_ops: list[str] = []
        if bool(self.noise_cfg.get("enabled", False)):
            active_ops.append("noise")
        if bool(self.reverb_cfg.get("enabled", False)):
            active_ops.append("reverb")
        if bool(self.telephony_cfg.get("enabled", False)):
            active_ops.append("telephony")

        if not active_ops:
            return out

        chosen = active_ops[int(gen.integers(0, len(active_ops)))]
        if chosen == "noise":
            snrs = self.noise_cfg.get("snr_db") or [0, 5, 10, 15, 20]
            snr_db = float(snrs[int(gen.integers(0, len(snrs)))])
            return self._noise(out, snr_db, sample_rate, gen)
        if chosen == "reverb":
            return self._reverb(out, sample_rate, gen)
        return self._telephony(out, sample_rate, gen)

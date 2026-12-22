"""Audio preprocessing primitives: mono conversion, resampling, loudness norm, and duration fix."""

from __future__ import annotations

from typing import Any

import numpy as np


def to_mono(waveform: np.ndarray) -> np.ndarray:
    """Convert a 1D or 2D waveform array to 1D float32 mono."""
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        # Handle both (channels, samples) and (samples, channels)
        if arr.shape[0] <= arr.shape[1]:
            return np.mean(arr, axis=0, dtype=np.float32)
        return np.mean(arr, axis=1, dtype=np.float32)
    raise ValueError(f"Expected 1D or 2D waveform, got shape {arr.shape}")


def resample_waveform(waveform: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    """Band-limited FFT resampling from ``orig_sr`` to ``target_sr``."""
    arr = to_mono(waveform)
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"Sample rates must be positive, got orig={orig_sr}, target={target_sr}")
    if orig_sr == target_sr or arr.size == 0:
        return arr.astype(np.float32, copy=False)

    n_in = arr.shape[0]
    n_out = max(1, int(round(n_in * target_sr / orig_sr)))
    spec_in = np.fft.rfft(arr.astype(np.float64))
    spec_out = np.zeros(n_out // 2 + 1, dtype=np.complex128)
    copy_bins = min(spec_in.shape[0], spec_out.shape[0])
    spec_out[:copy_bins] = spec_in[:copy_bins]
    resampled = np.fft.irfft(spec_out, n=n_out) * (n_out / n_in)
    return resampled.astype(np.float32)


def normalize_loudness(
    waveform: np.ndarray,
    target_dbfs: float = -20.0,
    peak_limit: float = 0.99,
) -> np.ndarray:
    """RMS loudness normalization with peak limiting to prevent clipping."""
    arr = to_mono(waveform)
    if arr.size == 0:
        return arr
    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    if rms < 1e-8:
        return arr.astype(np.float32, copy=True)

    target_rms = 10.0 ** (target_dbfs / 20.0)
    scaled = arr.astype(np.float64) * (target_rms / rms)
    peak = float(np.max(np.abs(scaled)))
    if peak > peak_limit > 0:
        scaled = scaled * (peak_limit / peak)
    return scaled.astype(np.float32)


def normalize_zero_mean_unit_var(
    waveform: np.ndarray,
    eps: float = 1e-7,
) -> np.ndarray:
    """Normalize a 1D waveform to zero mean and unit variance (matches Wav2Vec2FeatureExtractor)."""
    arr = to_mono(waveform).astype(np.float64)
    if arr.size == 0:
        return arr.astype(np.float32)
    mean = float(np.mean(arr))
    centered = arr - mean
    var = float(np.mean(np.square(centered)))
    if var < 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    normed = centered / float(np.sqrt(var + eps))
    return normed.astype(np.float32)


def fix_duration(
    waveform: np.ndarray,
    sample_rate: int,
    max_duration_sec: float = 10.0,
    mode: str = "center",
    rng: np.random.Generator | None = None,
    pad_short: bool = False,
) -> tuple[np.ndarray, int]:
    """Crop long waveforms (and optionally pad short ones) to ``max_duration_sec``.

    Args:
        waveform: 1D mono waveform.
        sample_rate: Sampling rate in Hz.
        max_duration_sec: Maximum allowed duration in seconds.
        mode: ``"random"`` for training crops or ``"center"`` for deterministic eval crops.
        rng: Optional NumPy Generator used when ``mode == "random"``.
        pad_short: If ``True``, right-pad shorter waveforms with zeros to ``max_samples``.

    Returns:
        ``(processed_waveform, valid_length)`` where ``valid_length`` counts non-padded samples.
    """
    arr = to_mono(waveform)
    max_samples = max(1, int(round(max_duration_sec * sample_rate)))
    n = arr.shape[0]

    if n > max_samples:
        if mode == "random":
            gen = rng if rng is not None else np.random.default_rng()
            start = int(gen.integers(0, n - max_samples + 1))
        elif mode == "center":
            start = (n - max_samples) // 2
        else:
            raise ValueError(f"Unsupported crop mode {mode!r}; expected 'random' or 'center'")
        cropped = arr[start : start + max_samples].astype(np.float32, copy=True)
        return cropped, max_samples

    if pad_short and n < max_samples:
        padded = np.zeros(max_samples, dtype=np.float32)
        padded[:n] = arr
        return padded, n

    return arr.astype(np.float32, copy=True), n


class AudioPreprocessor:
    """Configurable audio preprocessor driven by ``cfg['audio']``."""

    def __init__(
        self,
        sample_rate: int = 16000,
        mono: bool = True,
        max_duration_sec: float = 10.0,
        target_dbfs: float = -20.0,
        peak_limit: float = 0.99,
        pad_short: bool = False,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.mono = bool(mono)
        self.max_duration_sec = float(max_duration_sec)
        self.target_dbfs = float(target_dbfs)
        self.peak_limit = float(peak_limit)
        self.pad_short = bool(pad_short)

    @classmethod
    def from_config(cls, audio_cfg: dict[str, Any] | None) -> AudioPreprocessor:
        cfg = audio_cfg or {}
        return cls(
            sample_rate=int(cfg.get("sample_rate", 16000)),
            mono=bool(cfg.get("mono", True)),
            max_duration_sec=float(cfg.get("max_duration_sec", 10.0)),
            target_dbfs=float(cfg.get("target_dbfs", -20.0)),
            peak_limit=float(cfg.get("peak_limit", 0.99)),
            pad_short=bool(cfg.get("pad_short", False)),
        )

    def _prepare(self, waveform: np.ndarray, orig_sr: int) -> np.ndarray:
        arr = to_mono(waveform) if self.mono else np.asarray(waveform, dtype=np.float32)
        arr = resample_waveform(arr, orig_sr=orig_sr, target_sr=self.sample_rate)
        return normalize_loudness(
            arr,
            target_dbfs=self.target_dbfs,
            peak_limit=self.peak_limit,
        )

    def windows(
        self, waveform: np.ndarray, orig_sr: int, max_windows: int = 1
    ) -> list[tuple[np.ndarray, int, bool]]:
        """Split a clip into evenly spaced crops as ``(crop, valid_length, is_center)``.

        The number of windows is odd, so the center window always exists and is identical to
        the ``crop_mode="center"`` output. Clips that fit in one crop return only that crop.
        """
        arr = self._prepare(waveform, orig_sr)
        size = max(1, int(round(self.max_duration_sec * self.sample_rate)))
        n = arr.shape[0]
        count = 1 if n <= size else max(3, -(-n // size))
        count = min(count + (count + 1) % 2, max(1, int(max_windows)))
        count -= (count + 1) % 2
        if count == 1:
            crop, valid = fix_duration(
                arr, self.sample_rate, self.max_duration_sec, mode="center",
                pad_short=self.pad_short,
            )
            return [(crop, valid, True)]
        starts = [(n - size) * i // (count - 1) for i in range(count)]
        return [
            (arr[s : s + size].astype(np.float32, copy=True), size, i == count // 2)
            for i, s in enumerate(starts)
        ]

    def __call__(
        self,
        waveform: np.ndarray,
        orig_sr: int,
        crop_mode: str = "center",
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, int]:
        arr = self._prepare(waveform, orig_sr)
        return fix_duration(
            arr,
            sample_rate=self.sample_rate,
            max_duration_sec=self.max_duration_sec,
            mode=crop_mode,
            rng=rng,
            pad_short=self.pad_short,
        )

"""Audio resampling, loudness normalization, and acoustic/telephony degradation & augmentation."""

from ser.audio.augment import (
    TrainAugmenter,
    add_noise_snr,
    apply_channel_eq,
    apply_condition,
    apply_reverb,
    apply_telephony,
    derive_condition_seed,
    generate_pink_noise,
    generate_synthetic_rir,
    load_wav_mono,
    resolve_split_asset_files,
    save_wav_pcm16,
)
from ser.audio.preprocess import (
    AudioPreprocessor,
    fix_duration,
    normalize_loudness,
    normalize_zero_mean_unit_var,
    resample_waveform,
    to_mono,
)

__all__ = [
    "AudioPreprocessor",
    "TrainAugmenter",
    "add_noise_snr",
    "apply_channel_eq",
    "apply_condition",
    "apply_reverb",
    "apply_telephony",
    "derive_condition_seed",
    "fix_duration",
    "generate_pink_noise",
    "generate_synthetic_rir",
    "load_wav_mono",
    "normalize_loudness",
    "normalize_zero_mean_unit_var",
    "resample_waveform",
    "resolve_split_asset_files",
    "save_wav_pcm16",
    "to_mono",
]

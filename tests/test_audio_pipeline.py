from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ser.audio import (
    AudioPreprocessor,
    TrainAugmenter,
    add_noise_snr,
    apply_channel_eq,
    apply_condition,
    apply_reverb,
    apply_telephony,
    derive_condition_seed,
    fix_duration,
    load_wav_mono,
    normalize_loudness,
    normalize_zero_mean_unit_var,
    resample_waveform,
    resolve_split_asset_files,
    save_wav_pcm16,
    to_mono,
)
from ser.data import (
    AudioBatchCollator,
    ManifestAudioDataset,
    UtteranceRecord,
    write_manifest_csv,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_sine(freq_hz: float, sr: int = 16000, duration_sec: float = 1.0) -> np.ndarray:
    t = np.arange(int(sr * duration_sec), dtype=np.float32) / float(sr)
    return (0.25 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_to_mono_and_resample_48k_to_16k_preserves_frequency() -> None:
    stereo = np.stack([_make_sine(440.0, sr=48000, duration_sec=1.0)] * 2, axis=0)
    mono = to_mono(stereo)
    assert mono.ndim == 1
    assert mono.shape[0] == 48000

    down = resample_waveform(mono, orig_sr=48000, target_sr=16000)
    assert down.shape[0] == 16000
    freqs = np.fft.rfftfreq(down.shape[0], d=1.0 / 16000.0)
    peak_freq = float(freqs[int(np.argmax(np.abs(np.fft.rfft(down))))])
    assert abs(peak_freq - 440.0) <= 2.0


def test_normalize_loudness_hits_target_dbfs_without_clipping() -> None:
    quiet = _make_sine(440.0, sr=16000, duration_sec=1.0) * 0.05
    normed = normalize_loudness(quiet, target_dbfs=-20.0, peak_limit=0.99)
    rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(np.square(normed)))))
    assert abs(rms_db - (-20.0)) < 0.2
    assert float(np.max(np.abs(normed))) <= 0.99


def test_fix_duration_center_and_random_crops() -> None:
    long_wav = np.arange(16000 * 15, dtype=np.float32)
    center, valid_c = fix_duration(
        long_wav, sample_rate=16000, max_duration_sec=10.0, mode="center"
    )
    assert center.shape[0] == 160000
    assert valid_c == 160000
    assert center[0] == pytest.approx(40000.0)

    rng = np.random.default_rng(123)
    rand_crop, valid_r = fix_duration(
        long_wav, sample_rate=16000, max_duration_sec=10.0, mode="random", rng=rng
    )
    assert rand_crop.shape[0] == 160000
    assert valid_r == 160000

    short_wav = _make_sine(300.0, sr=16000, duration_sec=2.0)
    kept, valid_s = fix_duration(short_wav, sample_rate=16000, max_duration_sec=10.0)
    assert kept.shape[0] == 32000
    assert valid_s == 32000


@pytest.mark.parametrize("target_snr", [0.0, 10.0, 20.0])
def test_add_noise_snr_matches_target_db(target_snr: float) -> None:
    clean = _make_sine(500.0, sr=16000, duration_sec=2.0)
    noisy = add_noise_snr(clean, snr_db=target_snr, rng=np.random.default_rng(7))
    noise_component = noisy - clean
    sig_power = float(np.mean(np.square(clean.astype(np.float64))))
    noise_power = float(np.mean(np.square(noise_component.astype(np.float64))))
    measured_snr = 10.0 * np.log10(sig_power / noise_power)
    assert abs(measured_snr - target_snr) < 0.1


def test_apply_reverb_preserves_shape_and_finite_values() -> None:
    clean = _make_sine(600.0, sr=16000, duration_sec=1.5)
    rev = apply_reverb(clean, sample_rate=16000, rt60_sec=0.4, rng=np.random.default_rng(9))
    assert rev.shape == clean.shape
    assert np.all(np.isfinite(rev))
    # Reverb should alter the waveform while keeping RMS close to original
    assert not np.allclose(rev, clean)
    in_rms = float(np.sqrt(np.mean(np.square(clean))))
    out_rms = float(np.sqrt(np.mean(np.square(rev))))
    assert abs(in_rms - out_rms) / in_rms < 0.05


def test_apply_telephony_attenuates_out_of_band_frequencies() -> None:
    sr = 16000
    in_band = _make_sine(1000.0, sr=sr, duration_sec=1.0)
    low_oob = _make_sine(80.0, sr=sr, duration_sec=1.0)
    high_oob = _make_sine(5500.0, sr=sr, duration_sec=1.0)
    combo = in_band + low_oob + high_oob

    tel = apply_telephony(combo, sample_rate=sr, target_sr=8000, bandpass_hz=(300.0, 3400.0))
    assert tel.shape == combo.shape
    freqs = np.fft.rfftfreq(tel.shape[0], d=1.0 / sr)
    mag = np.abs(np.fft.rfft(tel))

    def bin_mag(hz: float) -> float:
        idx = int(np.argmin(np.abs(freqs - hz)))
        return float(mag[idx])

    assert bin_mag(1000.0) > bin_mag(80.0) * 15.0
    assert bin_mag(1000.0) > bin_mag(5500.0) * 15.0


def test_apply_condition_determinism_and_clean_baseline_augmenter() -> None:
    clean = _make_sine(800.0, sr=16000, duration_sec=1.0)
    aug_cfg = {
        "enabled": False,
        "noise": {"enabled": True, "snr_db": [0, 10, 20]},
        "reverb": {"enabled": True},
        "telephony": {"enabled": True, "target_sample_rate": 8000, "bandpass_hz": [300, 3400]},
    }
    clean_aug = TrainAugmenter(aug_cfg)
    assert np.array_equal(clean_aug(clean, sample_rate=16000), clean)

    for cond in ("clean", "noise_20db", "noise_10db", "noise_0db", "reverb", "telephony_8k"):
        out_a = apply_condition(clean, sample_rate=16000, condition=cond, aug_cfg=aug_cfg, seed=99)
        out_b = apply_condition(clean, sample_rate=16000, condition=cond, aug_cfg=aug_cfg, seed=99)
        assert np.array_equal(out_a, out_b)

    diff_a = apply_condition(
        clean, sample_rate=16000, condition="noise_10db", aug_cfg=aug_cfg, seed=1
    )
    diff_b = apply_condition(
        clean, sample_rate=16000, condition="noise_10db", aug_cfg=aug_cfg, seed=2
    )
    assert not np.array_equal(diff_a, diff_b)


def test_dataset_collator_and_build_corrupted_eval_cli(tmp_path: Path) -> None:
    # Create 2 tiny local WAV files so ManifestAudioDataset + --render-wav-dir are tested offline
    wav_a = tmp_path / "a.wav"
    wav_b = tmp_path / "b.wav"
    save_wav_pcm16(wav_a, _make_sine(500.0, sr=16000, duration_sec=0.5), sample_rate=16000)
    save_wav_pcm16(wav_b, _make_sine(700.0, sr=16000, duration_sec=0.8), sample_rate=16000)
    assert load_wav_mono(wav_a, target_sr=16000).shape[0] == 8000

    test_manifest = tmp_path / "test.csv"
    recs = [
        UtteranceRecord(
            utterance_id="th_001",
            audio_path=str(wav_a),
            speaker_id="th_s1",
            language="th",
            corpus="basis_th",
            emotion="happy",
            raw_label="happy",
            split="test",
            duration_sec=0.5,
        ),
        UtteranceRecord(
            utterance_id="en_001",
            audio_path=str(wav_b),
            speaker_id="en_s1",
            language="en",
            corpus="basis_en",
            emotion="angry",
            raw_label="angry",
            split="test",
            duration_sec=0.8,
        ),
    ]
    write_manifest_csv(test_manifest, recs)

    eval_out = tmp_path / "eval_conditions.csv"
    render_dir = tmp_path / "rendered"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/build_corrupted_eval.py"),
            "--config",
            str(REPO_ROOT / "configs/experiments/proposed.yaml"),
            "--input-manifest",
            str(test_manifest),
            "--output-manifest",
            str(eval_out),
            "--render-wav-dir",
            str(render_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    with eval_out.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2 * 6
    assert rows[0]["corruption_seed"] == str(derive_condition_seed(42, "th_001", "clean"))
    assert Path(rows[0]["audio_path"]).is_file()

    # Load through ManifestAudioDataset + AudioBatchCollator
    pre = AudioPreprocessor(sample_rate=16000, max_duration_sec=10.0)
    assert pre.sample_rate == 16000
    ds = ManifestAudioDataset(
        manifest_path=eval_out,
        audio_cfg={"sample_rate": 16000, "mono": True, "max_duration_sec": 10.0},
        aug_cfg={"enabled": False},
        is_train=False,
    )
    assert len(ds) == 12
    collator = AudioBatchCollator(return_tensors="np")
    batch = collator([ds[0], ds[1]])
    assert batch["input_values"].shape == (2, 12800)
    assert batch["attention_mask"].shape == (2, 12800)
    assert int(batch["attention_mask"][0].sum()) == 8000
    assert int(batch["attention_mask"][1].sum()) == 12800


def test_select_audio_from_hf_row_supports_v2_dict_v4_decoder_and_bytes(tmp_path: Path) -> None:
    from ser.data.dataset import _select_audio_from_hf_row

    rng = np.random.default_rng(0)
    sine = _make_sine(440.0, sr=16000, duration_sec=0.25)

    # 1) datasets v2/v3 dict["array"]
    wav1, sr1 = _select_audio_from_hf_row(
        {"audio": {"array": sine, "sampling_rate": 16000}},
        is_train=False,
        aug_cfg={},
        rng=rng,
    )
    assert sr1 == 16000
    assert wav1.shape == sine.shape

    # 2) datasets v4 torchcodec AudioDecoder-like object
    class _FakeSamples:
        def __init__(self, data: np.ndarray, sample_rate: int) -> None:
            self.data = data
            self.sample_rate = sample_rate

    class _FakeAudioDecoder:
        def get_all_samples(self) -> _FakeSamples:
            return _FakeSamples(np.stack([sine, sine], axis=0), 48000)

    wav2, sr2 = _select_audio_from_hf_row(
        {"audio": _FakeAudioDecoder()},
        is_train=False,
        aug_cfg={},
        rng=rng,
    )
    assert sr2 == 48000
    assert wav2.ndim == 1
    assert wav2.shape == sine.shape

    # 3) datasets Audio(decode=False) raw bytes dict
    wav_file = tmp_path / "sample.wav"
    save_wav_pcm16(wav_file, sine, sample_rate=16000)
    wav3, sr3 = _select_audio_from_hf_row(
        {"mic_con": {"bytes": wav_file.read_bytes(), "path": "sample.wav"}},
        is_train=False,
        aug_cfg={},
        rng=rng,
    )
    assert sr3 == 16000
    assert wav3.shape == sine.shape


def test_normalize_zero_mean_unit_var_and_dataset_input_norm(tmp_path: Path) -> None:
    sig = _make_sine(440.0, sr=16000, duration_sec=1.0) * 0.1 + 0.05
    normed = normalize_zero_mean_unit_var(sig)
    assert abs(float(np.mean(normed))) < 1e-5
    assert abs(float(np.std(normed)) - 1.0) < 1e-3

    # Silent waveform must not produce NaN/Inf
    silent = np.zeros(1600, dtype=np.float32)
    silent_norm = normalize_zero_mean_unit_var(silent)
    assert np.all(np.isfinite(silent_norm))
    assert float(np.max(np.abs(silent_norm))) == 0.0

    # End-to-end check inside ManifestAudioDataset across clean and noise_0db
    wav_path = tmp_path / "utt.wav"
    save_wav_pcm16(wav_path, _make_sine(500.0, sr=16000, duration_sec=0.5), sample_rate=16000)
    manifest = tmp_path / "eval.csv"
    with manifest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "utterance_id",
                "audio_path",
                "speaker_id",
                "language",
                "corpus",
                "emotion",
                "raw_label",
                "split",
                "duration_sec",
                "hf_dataset",
                "hf_config",
                "hf_split",
                "hf_row_idx",
                "condition",
                "corruption_seed",
            ],
        )
        writer.writeheader()
        for cond in ("clean", "noise_0db", "telephony_8k"):
            writer.writerow(
                {
                    "utterance_id": f"u_{cond}",
                    "audio_path": str(wav_path),
                    "speaker_id": "s1",
                    "language": "en",
                    "corpus": "basis_en",
                    "emotion": "happy",
                    "raw_label": "happy",
                    "split": "test",
                    "duration_sec": "0.5",
                    "hf_dataset": "",
                    "hf_config": "",
                    "hf_split": "",
                    "hf_row_idx": "",
                    "condition": cond,
                    "corruption_seed": "123",
                }
            )

    ds_norm = ManifestAudioDataset(
        manifest_path=manifest,
        audio_cfg={"sample_rate": 16000, "mono": True, "normalize_model_input": True},
        aug_cfg={"enabled": False},
        is_train=False,
    )
    for idx in range(len(ds_norm)):
        item = ds_norm[idx]
        arr = item["input_values"]
        assert abs(float(np.mean(arr))) < 1e-4
        assert abs(float(np.std(arr)) - 1.0) < 1e-2

    ds_raw = ManifestAudioDataset(
        manifest_path=manifest,
        audio_cfg={"sample_rate": 16000, "mono": True, "normalize_model_input": False},
        aug_cfg={"enabled": False},
        is_train=False,
    )
    raw_clean = ds_raw[0]["input_values"]
    assert abs(float(np.sqrt(np.mean(np.square(raw_clean)))) - 0.1) < 0.02


def test_resolve_split_asset_files_prevents_train_eval_leakage(tmp_path: Path) -> None:
    noise_train = tmp_path / "noise" / "train" / "n_train.wav"
    noise_eval = tmp_path / "noise" / "eval" / "n_eval.wav"
    rir_eval_only = tmp_path / "rir" / "eval" / "r_eval.wav"
    sine = _make_sine(300.0, sr=16000, duration_sec=0.2)
    save_wav_pcm16(noise_train, sine, sample_rate=16000)
    save_wav_pcm16(noise_eval, sine, sample_rate=16000)
    save_wav_pcm16(rir_eval_only, sine, sample_rate=16000)

    aug_cfg = {
        "enabled": True,
        "noise": {
            "enabled": True,
            "noise_dir": str(tmp_path / "noise"),
            "train_noise_dir": str(tmp_path / "noise" / "train"),
            "eval_noise_dir": str(tmp_path / "noise" / "eval"),
        },
        "reverb": {
            "enabled": True,
            "rir_dir": str(tmp_path / "rir"),
            "train_rir_dir": str(tmp_path / "rir" / "train"),
            "eval_rir_dir": str(tmp_path / "rir" / "eval"),
        },
    }
    train_aug = TrainAugmenter(aug_cfg)
    assert [p.name for p in train_aug.noise_files] == ["n_train.wav"]
    # Even though rir/eval exists, train must NEVER leak eval RIRs when rir/train is empty
    assert train_aug.rir_files == []

    eval_noise = resolve_split_asset_files(aug_cfg["noise"], split="eval", fallback_key="noise_dir")
    eval_rir = resolve_split_asset_files(aug_cfg["reverb"], split="eval", fallback_key="rir_dir")
    assert [p.name for p in eval_noise] == ["n_eval.wav"]
    assert [p.name for p in eval_rir] == ["r_eval.wav"]
    assert set(train_aug.noise_files).isdisjoint(set(eval_noise))


def test_reseed_rng_and_prepare_noise_rir_cli_dry_run(tmp_path: Path) -> None:
    wav_path = tmp_path / "utt.wav"
    save_wav_pcm16(wav_path, _make_sine(440.0, sr=16000, duration_sec=0.5), sample_rate=16000)
    manifest = tmp_path / "train.csv"
    write_manifest_csv(
        manifest,
        [
            UtteranceRecord(
                utterance_id="u1",
                audio_path=str(wav_path),
                speaker_id="s1",
                language="th",
                corpus="basis_th",
                emotion="neutral",
                raw_label="calm",
                split="train",
                duration_sec=0.5,
            )
        ],
    )
    ds = ManifestAudioDataset(
        manifest_path=manifest,
        audio_cfg={"sample_rate": 16000, "mono": True},
        aug_cfg={
            "enabled": True,
            "apply_prob": 1.0,
            "noise": {"enabled": True, "snr_db": [0, 10, 20]},
        },
        is_train=True,
        seed=42,
    )
    ds.reseed_rng(1001)
    sample_a1 = ds[0]["input_values"]
    ds.reseed_rng(1001)
    sample_a2 = ds[0]["input_values"]
    ds.reseed_rng(2002)
    sample_b = ds[0]["input_values"]
    assert np.array_equal(sample_a1, sample_a2)
    assert not np.array_equal(sample_a1, sample_b)

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/prepare_noise_rir.py"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_apply_channel_eq_and_train_augmenter_channel_eq() -> None:
    sr = 16000
    sig = _make_sine(400.0, sr=sr, duration_sec=1.0) + _make_sine(2400.0, sr=sr, duration_sec=1.0)
    shaped = apply_channel_eq(sig, sample_rate=sr, rng=np.random.default_rng(7))
    assert shaped.shape == sig.shape
    assert np.all(np.isfinite(shaped))
    assert not np.allclose(shaped, sig)
    in_rms = float(np.sqrt(np.mean(np.square(sig))))
    out_rms = float(np.sqrt(np.mean(np.square(shaped))))
    assert abs(in_rms - out_rms) / in_rms < 0.05

    aug = TrainAugmenter(
        {
            "enabled": True,
            "apply_prob": 0.0,
            "channel_eq": {"enabled": True, "prob": 1.0, "max_tilt_db": 6.0, "max_bell_db": 4.0},
        }
    )
    out = aug(sig, sample_rate=sr, rng=np.random.default_rng(11))
    assert out.shape == sig.shape
    assert not np.allclose(out, sig)

"""Remote-ready audio Dataset and batch collator for multilingual robust SER.

Heavy ML dependencies (``torch``, ``datasets``) are imported lazily so metadata tools
and DSP unit tests stay lightweight on Mac M4 without requiring PyTorch locally.
"""

from __future__ import annotations

import csv
import io
import wave
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ser.audio import (
    AudioPreprocessor,
    TrainAugmenter,
    apply_condition,
    derive_condition_seed,
    load_wav_mono,
    normalize_zero_mean_unit_var,
    resolve_split_asset_files,
    to_mono,
)
from ser.data.hf_fetcher import resolve_hf_token
from ser.data.schema import UtteranceRecord

DEFAULT_LANGUAGES: tuple[str, ...] = ("th", "zh", "ja", "ko", "en")
DEFAULT_EMOTIONS: tuple[str, ...] = ("neutral", "happy", "sad", "angry")


def read_eval_manifest_rows(path: str | Path) -> list[dict[str, str]]:
    """Read a standard or condition-expanded manifest CSV into raw row dicts."""
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _decode_audio_bytes(raw_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV/FLAC/OGG bytes via soundfile (preferred) with stdlib wave fallback."""
    try:
        import soundfile as sf  # type: ignore[import-not-found]

        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        return to_mono(np.asarray(data, dtype=np.float32)), int(sr)
    except ImportError:
        pass

    with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    if sampwidth == 2:
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if n_channels > 1:
        arr = arr.reshape(-1, n_channels)
    return to_mono(arr), int(sr)


def _extract_waveform_and_sr(audio_obj: Any) -> tuple[np.ndarray, int] | None:
    """Extract ``(mono_float32, sample_rate)`` from v2/v3 dict, v4 AudioDecoder, or raw bytes."""
    if audio_obj is None:
        return None

    # 1) datasets >= 4.0 torchcodec AudioDecoder
    if hasattr(audio_obj, "get_all_samples"):
        samples = audio_obj.get_all_samples()
        data = samples.data
        if hasattr(data, "detach"):
            data = data.detach().cpu().numpy()
        return to_mono(np.asarray(data, dtype=np.float32)), int(samples.sample_rate)

    # 2) Mapping / dict (datasets v2/v3 decoded dict or decode=False raw bytes dict)
    if isinstance(audio_obj, Mapping):
        if "array" in audio_obj and audio_obj["array"] is not None:
            return to_mono(np.asarray(audio_obj["array"], dtype=np.float32)), int(
                audio_obj["sampling_rate"]
            )
        raw_bytes = audio_obj.get("bytes")
        if raw_bytes is not None:
            return _decode_audio_bytes(bytes(raw_bytes))
        raw_path = audio_obj.get("path")
        if raw_path and Path(str(raw_path)).is_file():
            try:
                import soundfile as sf  # type: ignore[import-not-found]

                data, sr = sf.read(str(raw_path), dtype="float32", always_2d=False)
                return to_mono(np.asarray(data, dtype=np.float32)), int(sr)
            except ImportError:
                return load_wav_mono(str(raw_path), target_sr=16000), 16000

    # 3) Fallback for mapping-like objects that support __getitem__("array")
    try:
        arr = audio_obj["array"]
        sr = audio_obj["sampling_rate"]
        if arr is not None:
            return to_mono(np.asarray(arr, dtype=np.float32)), int(sr)
    except Exception:
        pass

    return None


def _select_audio_from_hf_row(
    hf_row: dict[str, Any],
    is_train: bool,
    aug_cfg: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Extract ``(waveform_1d, sample_rate)`` from a Hugging Face dataset row."""
    if "audio" in hf_row:
        extracted = _extract_waveform_and_sr(hf_row["audio"])
        if extracted is not None:
            return extracted

    # Handle multi-microphone corpora such as airesearch/thai-ser
    if is_train and bool(aug_cfg.get("enabled", False)):
        mic_candidates = aug_cfg.get("thai_ser_train_mics") or [
            "mic_con",
            "mic_clip",
            "mic_middle",
        ]
        available = [col for col in mic_candidates if col in hf_row and hf_row[col] is not None]
        if available:
            chosen = available[int(rng.integers(0, len(available)))]
            extracted = _extract_waveform_and_sr(hf_row[chosen])
            if extracted is not None:
                return extracted

    eval_mic = str(aug_cfg.get("thai_ser_eval_mic", "mic_con"))
    for fallback_col in (eval_mic, "mic_con", "mic_clip", "mic_middle", "mic_zoom"):
        if fallback_col in hf_row and hf_row[fallback_col] is not None:
            extracted = _extract_waveform_and_sr(hf_row[fallback_col])
            if extracted is not None:
                return extracted

    raise KeyError(f"Could not find an audio column in HF row keys: {sorted(hf_row.keys())}")


class ManifestAudioDataset:
    """PyTorch-compatible Dataset reading manifests with lazy HF Hub / local audio loading."""

    def __init__(
        self,
        manifest_path: str | Path,
        audio_cfg: dict[str, Any] | None = None,
        aug_cfg: dict[str, Any] | None = None,
        emotion_labels: list[str] | tuple[str, ...] = DEFAULT_EMOTIONS,
        language_labels: list[str] | tuple[str, ...] = DEFAULT_LANGUAGES,
        is_train: bool = False,
        seed: int = 42,
        audio_loader: Any = None,
        rows: list[dict[str, str]] | None = None,
        condition_assets: str = "eval",
    ) -> None:
        """``rows`` replaces the CSV contents; ``condition_assets`` picks the noise/RIR split.

        Validation must use ``condition_assets="train"`` so that model selection never hears
        the noise files reserved for the test conditions.
        """
        self.manifest_path = Path(manifest_path)
        self.rows = list(rows) if rows is not None else read_eval_manifest_rows(manifest_path)
        self.audio_cfg = audio_cfg or {}
        self.aug_cfg = aug_cfg or {}
        self.is_train = bool(is_train)
        self.seed = int(seed)
        self.emotion_to_id = {lbl: idx for idx, lbl in enumerate(emotion_labels)}
        self.language_to_id = {lang: idx for idx, lang in enumerate(language_labels)}

        self.preprocessor = AudioPreprocessor.from_config(self.audio_cfg)
        self.normalize_model_input = bool(self.audio_cfg.get("normalize_model_input", True))
        self.augmenter = TrainAugmenter(self.aug_cfg) if self.is_train else None
        speed_cfg = self.aug_cfg.get("speed_perturb") or {}
        self._speed_perturb = (
            speed_cfg
            if self.is_train and self.aug_cfg.get("enabled") and speed_cfg.get("enabled")
            else None
        )
        self._eval_noise_files = (
            resolve_split_asset_files(
                self.aug_cfg.get("noise"), split=condition_assets, fallback_key="noise_dir"
            )
            if not self.is_train
            else []
        )
        self._eval_rir_files = (
            resolve_split_asset_files(
                self.aug_cfg.get("reverb"), split=condition_assets, fallback_key="rir_dir"
            )
            if not self.is_train
            else []
        )
        self._custom_audio_loader = audio_loader
        self._hf_datasets: dict[tuple[str, str, str], Any] = {}
        self._rng = np.random.default_rng(self.seed)

    def reseed_rng(self, seed: int) -> None:
        """Re-seed the per-worker NumPy Generator (called by DataLoader worker_init_fn)."""
        self._rng = np.random.default_rng(int(seed))

    def __len__(self) -> int:
        return len(self.rows)

    def _load_hf_dataset(self, dataset_id: str, config: str, split: str) -> Any:
        key = (dataset_id, config, split)
        if key not in self._hf_datasets:
            try:
                import os

                from datasets import Audio, load_dataset
                from datasets.utils.logging import disable_progress_bar
            except ImportError as exc:
                raise ImportError(
                    "Loading remote Hugging Face audio requires the `datasets` package. "
                    "Install with `pip install -e '.[ml,hf]'`."
                ) from exc
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            disable_progress_bar()
            token = resolve_hf_token()
            print(
                f"[HF Dataset] Loading {dataset_id} ({config or 'default'}/{split or 'train'})...",
                flush=True,
            )
            ds = load_dataset(
                dataset_id,
                config or None,
                split=split or "train",
                token=token,
            )
            # Decode audio via soundfile/bytes to stay compatible across datasets v2/v3/v4
            # without depending on torchcodec/FFmpeg shared libraries.
            for col_name, feat in list(getattr(ds, "features", {}).items()):
                if isinstance(feat, Audio):
                    ds = ds.cast_column(col_name, Audio(decode=False))
            self._hf_datasets[key] = ds
        return self._hf_datasets[key]

    def preload_hf_datasets(self, indices: list[int] | None = None) -> None:
        """Pre-load unique HF datasets in the main process before DataLoader spawns workers."""
        target_rows = (
            [self.rows[i] for i in indices if 0 <= i < len(self.rows)]
            if indices is not None
            else self.rows
        )
        seen: set[tuple[str, str, str]] = set()
        for row in target_rows:
            audio_path = (row.get("audio_path") or "").strip()
            if audio_path and not audio_path.startswith("hf://") and Path(audio_path).is_file():
                continue
            ds_id = (row.get("hf_dataset") or "").strip()
            if not ds_id:
                continue
            cfg = (row.get("hf_config") or "default").strip()
            spl = (row.get("hf_split") or "train").strip()
            key = (ds_id, cfg, spl)
            if key not in seen:
                seen.add(key)
                self._load_hf_dataset(ds_id, cfg, spl)

    def _load_raw_audio(
        self, row: dict[str, str], rng: np.random.Generator
    ) -> tuple[np.ndarray, int]:
        if self._custom_audio_loader is not None:
            return self._custom_audio_loader(row)

        audio_path = (row.get("audio_path") or "").strip()
        if audio_path and not audio_path.startswith("hf://"):
            wav_path = Path(audio_path)
            if wav_path.is_file():
                sr = self.preprocessor.sample_rate
                return load_wav_mono(wav_path, target_sr=sr), sr

        hf_dataset = (row.get("hf_dataset") or "").strip()
        hf_config = (row.get("hf_config") or "default").strip()
        hf_split = (row.get("hf_split") or "train").strip()
        hf_row_idx_raw = (row.get("hf_row_idx") or "").strip()
        if not hf_dataset or not hf_row_idx_raw:
            raise FileNotFoundError(
                f"Neither local audio_path nor HF coordinates available for row: "
                f"{row.get('utterance_id')}"
            )

        ds = self._load_hf_dataset(hf_dataset, hf_config, hf_split)
        hf_row = ds[int(hf_row_idx_raw)]
        return _select_audio_from_hf_row(
            hf_row,
            is_train=self.is_train,
            aug_cfg=self.aug_cfg,
            rng=rng,
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        rec = UtteranceRecord.from_csv_row(row)
        rng = self._rng if self.is_train else np.random.default_rng(self.seed + index)

        waveform, orig_sr = self._load_raw_audio(row, rng=rng)
        if self._speed_perturb is not None and float(rng.random()) < float(
            self._speed_perturb.get("prob", 0.5)
        ):
            # Before cropping, so valid_length stays correct. Relabelling the sample rate
            # changes tempo and pitch together, like Kaldi speed perturbation.
            low, high = self._speed_perturb.get("range") or (0.95, 1.05)
            orig_sr = int(round(orig_sr * float(rng.uniform(float(low), float(high)))))
        crop_mode = "random" if self.is_train else "center"
        processed, valid_len = self.preprocessor(
            waveform,
            orig_sr=orig_sr,
            crop_mode=crop_mode,
            rng=rng,
        )
        if self.augmenter is not None:
            processed = self.augmenter(
                processed, sample_rate=self.preprocessor.sample_rate, rng=rng
            )
        return self._finish_item(index, row, rec, processed, valid_len)

    def get_windows(self, index: int, max_windows: int) -> list[dict[str, Any]]:
        """Return evenly spaced evaluation crops of one row (see ``AudioPreprocessor.windows``).

        Every window reuses the row's corruption seed, so the center window equals
        ``self[index]`` exactly.
        """
        if self.is_train:
            raise ValueError("get_windows is only defined for evaluation datasets")
        row = self.rows[index]
        rec = UtteranceRecord.from_csv_row(row)
        waveform, orig_sr = self._load_raw_audio(row, rng=np.random.default_rng(self.seed + index))
        return [
            {
                **self._finish_item(index, row, rec, crop, valid),
                "row_index": index,
                "is_center": is_center,
            }
            for crop, valid, is_center in self.preprocessor.windows(waveform, orig_sr, max_windows)
        ]

    def _finish_item(
        self,
        index: int,
        row: dict[str, str],
        rec: UtteranceRecord,
        processed: np.ndarray,
        valid_len: int,
    ) -> dict[str, Any]:
        condition = (row.get("condition") or "clean").strip().lower()
        if not self.is_train and condition != "clean":
            cond_seed_raw = (row.get("corruption_seed") or "").strip()
            cond_seed = int(cond_seed_raw) if cond_seed_raw else self.seed + index
            processed = apply_condition(
                processed,
                sample_rate=self.preprocessor.sample_rate,
                condition=condition,
                aug_cfg=self.aug_cfg,
                seed=cond_seed,
                noise_files=self._eval_noise_files,
                rir_files=self._eval_rir_files,
            )

        if self.normalize_model_input:
            if valid_len < processed.shape[0]:
                processed = processed.copy()
                processed[:valid_len] = normalize_zero_mean_unit_var(processed[:valid_len])
            else:
                processed = normalize_zero_mean_unit_var(processed)

        return {
            "input_values": processed,
            "valid_length": valid_len,
            "emotion_id": self.emotion_to_id[rec.emotion],
            "language_id": self.language_to_id[rec.language],
            "utterance_id": rec.utterance_id,
            "language": rec.language,
            "emotion": rec.emotion,
            "condition": condition,
        }


def seed_dataloader_worker(worker_id: int) -> None:
    """Seed Python, NumPy, and ``ManifestAudioDataset`` RNGs uniquely per worker & epoch."""
    import random

    import torch

    worker_seed = int(torch.initial_seed()) % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is None:
        return
    ds = worker_info.dataset
    while hasattr(ds, "dataset"):
        ds = ds.dataset
    if hasattr(ds, "reseed_rng"):
        ds.reseed_rng(worker_seed)


def expand_validation_rows(
    rows: list[dict[str, str]], conditions: list[str], base_seed: int = 42
) -> list[dict[str, str]]:
    """Return every row clean, followed by every row under one deterministic condition."""
    if not conditions:
        return list(rows)
    clean = [{**row, "condition": "clean", "corruption_seed": ""} for row in rows]
    corrupted = []
    for row in rows:
        seed = derive_condition_seed(base_seed, row["utterance_id"], "validation")
        corrupted.append(
            {
                **row,
                "condition": str(conditions[seed % len(conditions)]),
                "corruption_seed": str(seed),
            }
        )
    return clean + corrupted


class WindowedDataset:
    """Evaluation view yielding a list of windows per row; collate with ``collate_windows``."""

    def __init__(self, base: ManifestAudioDataset, max_windows: int, indices: list[int]) -> None:
        self.base = base
        self.max_windows = int(max_windows)
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> list[dict[str, Any]]:
        return self.base.get_windows(self.indices[position], self.max_windows)


def collate_windows(batch: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """Flatten per-row window lists into one padded tensor batch."""
    items = [item for windows in batch for item in windows]
    out = AudioBatchCollator(return_tensors="pt")(items)
    out["row_indices"] = [item["row_index"] for item in items]
    out["is_center"] = [item["is_center"] for item in items]
    return out


class AudioBatchCollator:
    """Dynamically pad variable-length waveforms and construct attention masks."""

    def __init__(self, return_tensors: str = "np") -> None:
        if return_tensors not in ("np", "pt"):
            raise ValueError(f"return_tensors must be 'np' or 'pt', got {return_tensors!r}")
        self.return_tensors = return_tensors

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        if not batch:
            raise ValueError("Cannot collate an empty batch")

        max_len = max(int(item["input_values"].shape[0]) for item in batch)
        bsz = len(batch)
        padded = np.zeros((bsz, max_len), dtype=np.float32)
        attn_mask = np.zeros((bsz, max_len), dtype=np.int64)

        for i, item in enumerate(batch):
            wav = item["input_values"]
            length = int(wav.shape[0])
            valid = min(length, int(item.get("valid_length", length)))
            padded[i, :length] = wav
            attn_mask[i, :valid] = 1

        emo_ids = np.array([int(item["emotion_id"]) for item in batch], dtype=np.int64)
        lang_ids = np.array([int(item["language_id"]) for item in batch], dtype=np.int64)

        if self.return_tensors == "pt":
            import torch

            return {
                "input_values": torch.from_numpy(padded),
                "attention_mask": torch.from_numpy(attn_mask),
                "emotion_labels": torch.from_numpy(emo_ids),
                "language_labels": torch.from_numpy(lang_ids),
                "utterance_ids": [item["utterance_id"] for item in batch],
                "languages": [item["language"] for item in batch],
                "conditions": [item["condition"] for item in batch],
            }

        return {
            "input_values": padded,
            "attention_mask": attn_mask,
            "emotion_labels": emo_ids,
            "language_labels": lang_ids,
            "utterance_ids": [item["utterance_id"] for item in batch],
            "languages": [item["language"] for item in batch],
            "conditions": [item["condition"] for item in batch],
        }

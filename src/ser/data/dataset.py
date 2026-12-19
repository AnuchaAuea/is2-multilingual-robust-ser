"""Remote-ready audio Dataset and batch collator for multilingual robust SER.

Heavy ML dependencies (``torch``, ``datasets``) are imported lazily so metadata tools
and DSP unit tests stay lightweight on Mac M4 without requiring PyTorch locally.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from ser.audio import AudioPreprocessor, TrainAugmenter, apply_condition, load_wav_mono
from ser.data.hf_fetcher import resolve_hf_token
from ser.data.schema import UtteranceRecord

DEFAULT_LANGUAGES: tuple[str, ...] = ("th", "zh", "ja", "ko", "en")
DEFAULT_EMOTIONS: tuple[str, ...] = ("neutral", "happy", "sad", "angry")


def read_eval_manifest_rows(path: str | Path) -> list[dict[str, str]]:
    """Read a standard or condition-expanded manifest CSV into raw row dicts."""
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _select_audio_from_hf_row(
    hf_row: dict[str, Any],
    is_train: bool,
    aug_cfg: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Extract ``(waveform_1d, sample_rate)`` from a Hugging Face dataset row."""
    if "audio" in hf_row and isinstance(hf_row["audio"], dict):
        audio = hf_row["audio"]
        return np.asarray(audio["array"], dtype=np.float32), int(audio["sampling_rate"])

    # Handle multi-microphone corpora such as airesearch/thai-ser
    if is_train and bool(aug_cfg.get("enabled", False)):
        mic_candidates = aug_cfg.get("thai_ser_train_mics") or [
            "mic_con",
            "mic_clip",
            "mic_middle",
        ]
        available = [
            col
            for col in mic_candidates
            if col in hf_row
            and isinstance(hf_row[col], dict)
            and hf_row[col].get("array") is not None
        ]
        if available:
            chosen = available[int(rng.integers(0, len(available)))]
            audio = hf_row[chosen]
            return np.asarray(audio["array"], dtype=np.float32), int(audio["sampling_rate"])

    eval_mic = str(aug_cfg.get("thai_ser_eval_mic", "mic_con"))
    for fallback_col in (eval_mic, "mic_con", "mic_clip", "mic_middle", "mic_zoom"):
        if (
            fallback_col in hf_row
            and isinstance(hf_row[fallback_col], dict)
            and hf_row[fallback_col].get("array") is not None
        ):
            audio = hf_row[fallback_col]
            return np.asarray(audio["array"], dtype=np.float32), int(audio["sampling_rate"])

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
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.rows = read_eval_manifest_rows(self.manifest_path)
        self.audio_cfg = audio_cfg or {}
        self.aug_cfg = aug_cfg or {}
        self.is_train = bool(is_train)
        self.seed = int(seed)
        self.emotion_to_id = {lbl: idx for idx, lbl in enumerate(emotion_labels)}
        self.language_to_id = {lang: idx for idx, lang in enumerate(language_labels)}

        self.preprocessor = AudioPreprocessor.from_config(self.audio_cfg)
        self.augmenter = TrainAugmenter(self.aug_cfg) if self.is_train else None
        self._custom_audio_loader = audio_loader
        self._hf_datasets: dict[tuple[str, str, str], Any] = {}
        self._rng = np.random.default_rng(self.seed)

    def __len__(self) -> int:
        return len(self.rows)

    def _load_hf_dataset(self, dataset_id: str, config: str, split: str) -> Any:
        key = (dataset_id, config, split)
        if key not in self._hf_datasets:
            try:
                from datasets import load_dataset
            except ImportError as exc:
                raise ImportError(
                    "Loading remote Hugging Face audio requires the `datasets` package. "
                    "Install with `pip install -e '.[ml,hf]'`."
                ) from exc
            token = resolve_hf_token()
            self._hf_datasets[key] = load_dataset(
                dataset_id,
                config or None,
                split=split or "train",
                token=token,
            )
        return self._hf_datasets[key]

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
        crop_mode = "random" if self.is_train else "center"
        processed, valid_len = self.preprocessor(
            waveform,
            orig_sr=orig_sr,
            crop_mode=crop_mode,
            rng=rng,
        )

        condition = (row.get("condition") or "clean").strip().lower()
        if self.is_train and self.augmenter is not None:
            processed = self.augmenter(
                processed, sample_rate=self.preprocessor.sample_rate, rng=rng
            )
        elif not self.is_train and condition != "clean":
            cond_seed_raw = (row.get("corruption_seed") or "").strip()
            cond_seed = int(cond_seed_raw) if cond_seed_raw else self.seed + index
            processed = apply_condition(
                processed,
                sample_rate=self.preprocessor.sample_rate,
                condition=condition,
                aug_cfg=self.aug_cfg,
                seed=cond_seed,
            )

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

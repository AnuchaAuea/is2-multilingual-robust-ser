"""Standard manifest schema and CSV I/O helpers for multilingual SER."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

MANIFEST_COLUMNS: tuple[str, ...] = (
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
)


@dataclass
class UtteranceRecord:
    """Single standardized utterance entry in a multilingual SER manifest."""

    utterance_id: str
    audio_path: str
    speaker_id: str
    language: str
    corpus: str
    emotion: str
    raw_label: str
    split: str = ""
    duration_sec: float | None = None
    hf_dataset: str = ""
    hf_config: str = ""
    hf_split: str = ""
    hf_row_idx: int | None = None

    def to_csv_row(self) -> dict[str, str]:
        raw = asdict(self)
        row: dict[str, str] = {}
        for col in MANIFEST_COLUMNS:
            val = raw[col]
            if val is None:
                row[col] = ""
            elif col == "duration_sec":
                row[col] = f"{float(val):.4f}"
            else:
                row[col] = str(val)
        return row

    @classmethod
    def from_csv_row(cls, row: dict[str, str]) -> UtteranceRecord:
        dur_raw = (row.get("duration_sec") or "").strip()
        idx_raw = (row.get("hf_row_idx") or "").strip()
        return cls(
            utterance_id=row["utterance_id"],
            audio_path=row.get("audio_path", ""),
            speaker_id=row["speaker_id"],
            language=row["language"],
            corpus=row["corpus"],
            emotion=row["emotion"],
            raw_label=row.get("raw_label", ""),
            split=row.get("split", ""),
            duration_sec=float(dur_raw) if dur_raw else None,
            hf_dataset=row.get("hf_dataset", ""),
            hf_config=row.get("hf_config", ""),
            hf_split=row.get("hf_split", ""),
            hf_row_idx=int(idx_raw) if idx_raw else None,
        )


def write_manifest_csv(path: str | Path, records: Iterable[UtteranceRecord]) -> int:
    """Write standardized utterance records to a CSV file. Returns row count."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        for rec in records:
            writer.writerow(rec.to_csv_row())
            count += 1
    return count


def read_manifest_csv(path: str | Path) -> list[UtteranceRecord]:
    """Read standardized utterance records from a manifest CSV file."""
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return [UtteranceRecord.from_csv_row(row) for row in reader]

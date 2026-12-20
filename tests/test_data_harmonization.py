from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ser.data import (
    UtteranceRecord,
    assign_speaker_disjoint_splits,
    cap_neutral_records,
    harmonize_corpus_rows,
    harmonize_row,
    read_manifest_csv,
    validate_speaker_disjoint,
    write_manifest_csv,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CANONICAL = ["neutral", "happy", "sad", "angry"]


def test_basis_intensity_neutral_overrides_steer() -> None:
    corpus_cfg = {
        "name": "basis_th",
        "language": "th",
        "label_column": "steer",
        "intensity_override": {
            "column": "intensity",
            "value": "neutral",
            "target_label": "neutral",
        },
        "label_map": {"angry": "angry", "happy": "happy", "sad": "sad"},
    }
    # Crucial basis-global-emotions rule: intensity=='neutral' overrides steer=='angry'
    emo, raw, reason = harmonize_row(
        {"steer": "angry", "intensity": "neutral"},
        corpus_cfg,
        CANONICAL,
    )
    assert emo == "neutral"
    assert reason == ""
    assert "intensity=neutral" in raw

    # Medium/full intensity uses steer normally
    emo_full, _, reason_full = harmonize_row(
        {"steer": "angry", "intensity": "full"},
        corpus_cfg,
        CANONICAL,
    )
    assert emo_full == "angry"
    assert reason_full == ""


def test_harmonize_drops_delivery_styles_and_duration_outliers() -> None:
    corpus_cfg = {
        "name": "basis_en",
        "language": "en",
        "label_column": "steer",
        "duration_column": "duration_s",
        "min_duration_sec": 0.5,
        "max_duration_sec": 10.0,
        "intensity_override": {
            "column": "intensity",
            "value": "neutral",
            "target_label": "neutral",
        },
        "label_map": {"excited": "happy", "crying": "sad", "frustrated": "angry"},
    }
    rows = [
        {
            "recording_id": "r1",
            "speaker_id": "s1",
            "steer": "excited",
            "intensity": "full",
            "duration_s": 2.1,
        },
        {
            "recording_id": "r2",
            "speaker_id": "s1",
            "steer": "singing",
            "intensity": "full",
            "duration_s": 2.1,
        },
        {
            "recording_id": "r3",
            "speaker_id": "s1",
            "steer": "crying",
            "intensity": "full",
            "duration_s": 0.2,
        },
        {
            "recording_id": "r4",
            "speaker_id": "s2",
            "steer": "frustrated",
            "intensity": "medium",
            "duration_s": 3.0,
        },
    ]
    records, drops = harmonize_corpus_rows(rows, corpus_cfg, CANONICAL)
    assert len(records) == 2
    assert {r.emotion for r in records} == {"happy", "angry"}
    assert drops["unmapped_label:singing"] == 1
    assert drops["duration_too_short"] == 1


def test_cap_neutral_records_is_deterministic_and_preserves_speakers() -> None:
    records: list[UtteranceRecord] = []
    # 10 speakers each with 1 happy + 5 neutral -> neutral=50, happy=10
    for s in range(10):
        spk = f"basis_th_s{s:02d}"
        records.append(
            UtteranceRecord(
                utterance_id=f"u_hap_{s}",
                audio_path="",
                speaker_id=spk,
                language="th",
                corpus="basis_th",
                emotion="happy",
                raw_label="happy",
            )
        )
        for j in range(5):
            records.append(
                UtteranceRecord(
                    utterance_id=f"u_neu_{s}_{j}",
                    audio_path="",
                    speaker_id=spk,
                    language="th",
                    corpus="basis_th",
                    emotion="neutral",
                    raw_label="neutral",
                )
            )

    capped_a, stats_a = cap_neutral_records(records, max_ratio=1.2, seed=42)
    capped_b, _ = cap_neutral_records(records, max_ratio=1.2, seed=42)

    neutrals = [r for r in capped_a if r.emotion == "neutral"]
    assert len(neutrals) == 12
    assert stats_a["th:basis_th"]["after"] == 12
    # All 10 speakers should still appear in capped neutrals via round-robin
    assert len({r.speaker_id for r in neutrals}) == 10
    assert [r.utterance_id for r in capped_a] == [r.utterance_id for r in capped_b]


def test_speaker_disjoint_splits_and_leakage_validation() -> None:
    records: list[UtteranceRecord] = []
    for spk_idx in range(12):
        for emo in CANONICAL:
            records.append(
                UtteranceRecord(
                    utterance_id=f"u_{spk_idx}_{emo}",
                    audio_path="",
                    speaker_id=f"corpus_spk{spk_idx:02d}",
                    language="th",
                    corpus="basis_th",
                    emotion=emo,
                    raw_label=emo,
                )
            )

    split_recs = assign_speaker_disjoint_splits(
        records,
        split_ratios={"train": 0.70, "val": 0.15, "test": 0.15},
        seed=42,
    )
    validate_speaker_disjoint(split_recs)
    splits_seen = {r.split for r in split_recs}
    assert splits_seen == {"train", "val", "test"}

    # Force a speaker leak and ensure validator catches it
    leaked = list(split_recs)
    target_spk = leaked[0].speaker_id
    other_split = "test" if leaked[0].split != "test" else "train"
    leaked.append(
        UtteranceRecord(
            utterance_id="u_leak",
            audio_path="",
            speaker_id=target_spk,
            language="th",
            corpus="basis_th",
            emotion="happy",
            raw_label="happy",
            split=other_split,
        )
    )
    with pytest.raises(ValueError, match="Speaker leakage"):
        validate_speaker_disjoint(leaked)


def test_speaker_disjoint_enforces_min_eval_speakers_on_10_speaker_corpus() -> None:
    records: list[UtteranceRecord] = []
    for spk_idx in range(10):
        for emo in CANONICAL:
            records.append(
                UtteranceRecord(
                    utterance_id=f"esd_{spk_idx}_{emo}",
                    audio_path="",
                    speaker_id=f"esd_spk{spk_idx:02d}",
                    language="zh",
                    corpus="esd_zh",
                    emotion=emo,
                    raw_label=emo,
                )
            )
    split_recs = assign_speaker_disjoint_splits(
        records,
        split_ratios={"train": 0.70, "val": 0.15, "test": 0.15},
        seed=42,
        min_eval_speakers=2,
    )
    validate_speaker_disjoint(split_recs)
    val_spks = {r.speaker_id for r in split_recs if r.split == "val"}
    test_spks = {r.speaker_id for r in split_recs if r.split == "test"}
    train_spks = {r.speaker_id for r in split_recs if r.split == "train"}
    assert len(val_spks) >= 2
    assert len(test_spks) >= 2
    assert len(train_spks) == 10 - len(val_spks) - len(test_spks)


def test_prepare_manifests_cli_end_to_end_local_jsonl(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "mock_basis.jsonl"
    mock_rows = []
    for spk in range(8):
        for idx, (steer, inten) in enumerate(
            [
                ("angry", "neutral"),
                ("happy", "full"),
                ("sad", "medium"),
                ("frustrated", "full"),
                ("singing", "full"),
            ]
        ):
            mock_rows.append(
                {
                    "recording_id": f"rec_{spk}_{idx}",
                    "speaker_id": f"u_{spk:02d}",
                    "steer": steer,
                    "intensity": inten,
                    "duration_s": 2.5,
                }
            )
    jsonl_path.write_text(
        "\n".join(json.dumps(r) for r in mock_rows) + "\n",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "mock_config.yaml"
    out_dir = tmp_path / "manifests"
    cfg_path.write_text(
        f"""
project:
  seed: 42
labels:
  - neutral
  - happy
  - sad
  - angry
data:
  manifest_dir: {out_dir}
  neutral_cap_ratio: 1.5
  split_ratios:
    train: 0.70
    val: 0.15
    test: 0.15
  corpora:
    - name: mock_th
      language: th
      source_type: local_jsonl
      local_path: {jsonl_path}
      utterance_id_column: recording_id
      speaker_column: speaker_id
      label_column: steer
      duration_column: duration_s
      intensity_override:
        column: intensity
        value: neutral
        target_label: neutral
      label_map:
        happy: happy
        sad: sad
        frustrated: angry
""".strip()
        + "\n",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/prepare_manifests.py"),
            "--config",
            str(cfg_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Speaker disjoint: PASS" in proc.stdout

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["speaker_disjoint"] is True
    assert summary["total_utterances"] == 32  # 8 speakers * 4 kept emotions (singing dropped)
    assert summary["by_emotion"] == {"angry": 8, "happy": 8, "neutral": 8, "sad": 8}

    all_recs = read_manifest_csv(out_dir / "all.csv")
    assert len(all_recs) == 32
    validate_speaker_disjoint(all_recs)

    # Roundtrip write/read check
    roundtrip = tmp_path / "rt.csv"
    assert write_manifest_csv(roundtrip, all_recs) == 32
    assert len(read_manifest_csv(roundtrip)) == 32


def test_multilingual_5lang_config_dry_run() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/prepare_manifests.py"),
            "--config",
            str(REPO_ROOT / "configs/data/multilingual_5lang.yaml"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["labels"] == ["neutral", "happy", "sad", "angry"]
    assert payload["data"]["languages"] == ["th", "zh", "ja", "ko", "en"]
    assert len(payload["data"]["corpora"]) == 8


def test_hf_fetcher_halves_window_on_422_scan_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from ser.data import hf_fetcher

    seen_lengths: list[int] = []

    def fake_get_json(url: str, token: str | None = None, retries: int = 4) -> dict[str, object]:
        assert "length=" in url
        length = int(url.split("length=")[1].split("&")[0])
        seen_lengths.append(length)
        if length > 25:
            raise hf_fetcher._ScanLimitError("too large")
        return {
            "num_rows_total": 100,
            "rows": [
                {"row_idx": i, "row": {"speaker_id": f"s{i}", "steer": "happy", "audio": b"x"}}
                for i in range(length)
            ],
        }

    monkeypatch.setattr(hf_fetcher, "_http_get_json", fake_get_json)
    rows, total = hf_fetcher._fetch_hf_rows_window(
        dataset="basis-ai/basis-global-emotions",
        config="ja-JP",
        split="train",
        offset=1000,
        length=100,
        token=None,
    )
    assert seen_lengths == [100, 50, 25]
    assert total == 100
    assert len(rows) == 25
    assert "audio" not in rows[0]

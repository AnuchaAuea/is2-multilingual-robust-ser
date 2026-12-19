"""Cross-corpus emotion label harmonization and neutral-class capping."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Any

from ser.data.schema import UtteranceRecord


def _safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def harmonize_row(
    raw_row: dict[str, Any],
    corpus_cfg: dict[str, Any],
    canonical_labels: list[str] | tuple[str, ...],
) -> tuple[str | None, str, str]:
    """Map one raw metadata row to a canonical emotion label.

    Returns:
        ``(canonical_label, raw_label_str, drop_reason)`` where ``canonical_label`` is ``None``
        if the row should be excluded and ``drop_reason`` is ``""`` when kept.
    """
    canonical_set = {str(lbl).strip().lower() for lbl in canonical_labels}
    label_col = str(corpus_cfg.get("label_column", "emotion"))
    raw_label = str(raw_row.get(label_col, "") or "").strip()

    # Optional duration filter
    dur_col = corpus_cfg.get("duration_column")
    duration = _safe_float(raw_row.get(dur_col)) if dur_col else None
    min_dur = _safe_float(corpus_cfg.get("min_duration_sec"))
    max_dur = _safe_float(corpus_cfg.get("max_duration_sec"))
    if duration is not None:
        if min_dur is not None and duration < min_dur:
            return None, raw_label, "duration_too_short"
        if max_dur is not None and duration > max_dur:
            return None, raw_label, "duration_too_long"

    # Optional quality filter (e.g., nisqa_mos for basis-global-emotions)
    quality_col = corpus_cfg.get("quality_column")
    min_quality = _safe_float(corpus_cfg.get("min_quality"))
    if quality_col and min_quality is not None:
        q_val = _safe_float(raw_row.get(quality_col))
        if q_val is not None and q_val < min_quality:
            return None, raw_label, "quality_below_threshold"

    # Optional language filter inside a multilingual table (e.g. ESD zh vs en)
    lang_filter_col = corpus_cfg.get("language_filter_column")
    lang_filter_val = corpus_cfg.get("language_filter_value")
    if lang_filter_col and lang_filter_val is not None:
        actual_lang = str(raw_row.get(lang_filter_col, "") or "").strip().lower()
        if actual_lang != str(lang_filter_val).strip().lower():
            return None, raw_label, "language_filtered_out"

    # Intensity override (critical for basis-global-emotions where intensity=='neutral'
    # still carries the series steer label).
    override_cfg = corpus_cfg.get("intensity_override")
    if isinstance(override_cfg, dict):
        ov_col = str(override_cfg.get("column", "intensity"))
        ov_val = str(override_cfg.get("value", "neutral")).strip().lower()
        ov_target = str(override_cfg.get("target_label", "neutral")).strip().lower()
        actual_intensity = str(raw_row.get(ov_col, "") or "").strip().lower()
        if actual_intensity == ov_val:
            if ov_target in canonical_set:
                effective_raw = f"{raw_label}|intensity={actual_intensity}" if raw_label else ov_val
                return ov_target, effective_raw, ""
            return None, raw_label, "override_target_not_canonical"

    if not raw_label:
        return None, raw_label, "missing_label"

    raw_label_map = corpus_cfg.get("label_map") or {}
    normalized_map = {
        str(k).strip().lower(): str(v).strip().lower() for k, v in raw_label_map.items()
    }

    key = raw_label.lower()
    if normalized_map:
        mapped = normalized_map.get(key)
        if mapped is None:
            return None, raw_label, f"unmapped_label:{key}"
    else:
        mapped = key

    if mapped not in canonical_set:
        return None, raw_label, f"non_canonical:{mapped}"

    return mapped, raw_label, ""


def harmonize_corpus_rows(
    rows: list[dict[str, Any]],
    corpus_cfg: dict[str, Any],
    canonical_labels: list[str] | tuple[str, ...],
) -> tuple[list[UtteranceRecord], Counter[str]]:
    """Convert raw fetched metadata rows for a corpus into standardized UtteranceRecords."""
    corpus_name = str(corpus_cfg["name"])
    language = str(corpus_cfg["language"]).strip().lower()
    hf_dataset = str(corpus_cfg.get("hf_dataset", ""))
    hf_config = str(corpus_cfg.get("hf_config", "default"))
    hf_split = str(corpus_cfg.get("hf_split", "train"))

    utt_id_col = corpus_cfg.get("utterance_id_column")
    speaker_col = str(corpus_cfg.get("speaker_column", "speaker_id"))
    dur_col = corpus_cfg.get("duration_column")
    audio_path_col = corpus_cfg.get("audio_path_column")

    records: list[UtteranceRecord] = []
    drop_stats: Counter[str] = Counter()

    for idx, entry in enumerate(rows):
        row_idx = entry.get("_hf_row_idx", idx)
        emotion, raw_label, drop_reason = harmonize_row(entry, corpus_cfg, canonical_labels)
        if emotion is None:
            drop_stats[drop_reason] += 1
            continue

        raw_spk = str(entry.get(speaker_col, "") or "").strip()
        if not raw_spk:
            drop_stats["missing_speaker_id"] += 1
            continue
        speaker_id = f"{corpus_name}_{raw_spk}"

        raw_utt = str(entry.get(utt_id_col, "") or "").strip() if utt_id_col else ""
        utterance_id = f"{corpus_name}_{raw_utt}" if raw_utt else f"{corpus_name}_row{row_idx:06d}"

        if audio_path_col and entry.get(audio_path_col):
            audio_path = str(entry[audio_path_col])
        elif hf_dataset:
            audio_path = f"hf://{hf_dataset}/{hf_config}/{hf_split}/{row_idx}"
        else:
            audio_path = ""

        duration = _safe_float(entry.get(dur_col)) if dur_col else None

        records.append(
            UtteranceRecord(
                utterance_id=utterance_id,
                audio_path=audio_path,
                speaker_id=speaker_id,
                language=language,
                corpus=corpus_name,
                emotion=emotion,
                raw_label=raw_label,
                split="",
                duration_sec=duration,
                hf_dataset=hf_dataset,
                hf_config=hf_config,
                hf_split=hf_split,
                hf_row_idx=int(row_idx) if row_idx is not None else None,
            )
        )

    return records, drop_stats


def cap_neutral_records(
    records: list[UtteranceRecord],
    max_ratio: float | None = 1.25,
    neutral_label: str = "neutral",
    seed: int = 42,
) -> tuple[list[UtteranceRecord], dict[str, dict[str, int]]]:
    """Deterministically cap the neutral class per (language, corpus) preserving speaker diversity.

    For each ``(language, corpus)`` group, the neutral class is capped at
    ``round(max_ratio * max(count of non-neutral emotions))``. Sampling rotates round-robin
    across speakers so every speaker retains representation.
    """
    if max_ratio is None or max_ratio <= 0:
        return list(records), {}

    grouped: dict[tuple[str, str], list[UtteranceRecord]] = defaultdict(list)
    for rec in records:
        grouped[(rec.language, rec.corpus)].append(rec)

    rng = random.Random(seed)
    kept: list[UtteranceRecord] = []
    cap_stats: dict[str, dict[str, int]] = {}

    for (lang, corpus), group in sorted(grouped.items()):
        non_neutral = [r for r in group if r.emotion != neutral_label]
        neutrals = [r for r in group if r.emotion == neutral_label]

        if not non_neutral or not neutrals:
            kept.extend(group)
            continue

        non_neutral_counts = Counter(r.emotion for r in non_neutral)
        max_other = max(non_neutral_counts.values())
        cap = max(1, round(max_other * max_ratio))

        if len(neutrals) <= cap:
            kept.extend(group)
            continue

        # Round-robin across speakers (deterministic shuffle per speaker) to preserve diversity.
        by_speaker: dict[str, list[UtteranceRecord]] = defaultdict(list)
        for rec in neutrals:
            by_speaker[rec.speaker_id].append(rec)

        speakers = sorted(by_speaker.keys())
        rng.shuffle(speakers)
        for spk in speakers:
            by_speaker[spk].sort(key=lambda r: r.utterance_id)
            rng.shuffle(by_speaker[spk])

        selected_neutrals: list[UtteranceRecord] = []
        cursor = 0
        while len(selected_neutrals) < cap:
            progressed = False
            for spk in speakers:
                bucket = by_speaker[spk]
                if cursor < len(bucket):
                    selected_neutrals.append(bucket[cursor])
                    progressed = True
                    if len(selected_neutrals) >= cap:
                        break
            if not progressed:
                break
            cursor += 1

        selected_neutrals.sort(key=lambda r: r.utterance_id)
        kept.extend(non_neutral)
        kept.extend(selected_neutrals)
        cap_stats[f"{lang}:{corpus}"] = {
            "before": len(neutrals),
            "after": len(selected_neutrals),
            "dropped": len(neutrals) - len(selected_neutrals),
            "cap_limit": cap,
        }

    return kept, cap_stats

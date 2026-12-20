"""Speaker-disjoint stratified splitting and manifest summary reporting."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Any

from ser.data.schema import UtteranceRecord

DEFAULT_SPLIT_RATIOS: dict[str, float] = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}


def assign_speaker_disjoint_splits(
    records: list[UtteranceRecord],
    split_ratios: dict[str, float] | None = None,
    seed: int = 42,
    min_eval_speakers: int = 2,
) -> list[UtteranceRecord]:
    """Assign ``train`` / ``val`` / ``test`` splits with zero speaker overlap per corpus.

    Speakers within each ``(language, corpus)`` group are assigned greedily (largest speakers
    first, deterministic tie-breaking via ``seed``) to whichever split minimizes the normalized
    squared error between current and target per-emotion counts. When a corpus has enough
    speakers (``>= len(split_names) * min_eval_speakers``), ``val`` and ``test`` are each
    guaranteed at least ``min_eval_speakers`` unique speakers to avoid single-speaker eval bias.
    """
    ratios = dict(split_ratios or DEFAULT_SPLIT_RATIOS)
    split_names = [s for s in ("train", "val", "test") if s in ratios and ratios[s] > 0]
    if not split_names:
        raise ValueError("split_ratios must contain at least one positive split weight")

    total_weight = sum(ratios[s] for s in split_names)
    norm_ratios = {s: ratios[s] / total_weight for s in split_names}
    min_eval_req = max(1, int(min_eval_speakers))

    by_group: dict[tuple[str, str], list[UtteranceRecord]] = defaultdict(list)
    for rec in records:
        by_group[(rec.language, rec.corpus)].append(rec)

    rng = random.Random(seed)
    assigned: list[UtteranceRecord] = []

    for (_lang, _corpus), group_records in sorted(by_group.items()):
        by_speaker: dict[str, list[UtteranceRecord]] = defaultdict(list)
        for rec in group_records:
            by_speaker[rec.speaker_id].append(rec)

        speakers = sorted(by_speaker.keys())
        if len(speakers) < len(split_names):
            raise ValueError(
                f"Cannot perform speaker-disjoint split across {split_names} for "
                f"{_lang}:{_corpus}: only {len(speakers)} unique speaker(s) available."
            )

        # Require at least min_eval_req speakers in val/test when corpus has enough speakers.
        can_enforce_eval_min = len(speakers) >= len(split_names) * min_eval_req
        min_speakers_req: dict[str, int] = {
            sp: (min_eval_req if (sp in ("val", "test") and can_enforce_eval_min) else 1)
            for sp in split_names
        }

        # Deterministic tie-break order, then sort largest speaker groups first.
        tie_order = {spk: idx for idx, spk in enumerate(speakers)}
        rng.shuffle(speakers)
        for idx, spk in enumerate(speakers):
            tie_order[spk] = idx
        speakers.sort(key=lambda s: (-len(by_speaker[s]), tie_order[s]))

        emotions = sorted({r.emotion for r in group_records})
        total_by_emo = Counter(r.emotion for r in group_records)
        target_counts: dict[str, dict[str, float]] = {
            sp: {emo: total_by_emo[emo] * norm_ratios[sp] for emo in emotions}
            for sp in split_names
        }
        target_totals: dict[str, float] = {
            sp: len(group_records) * norm_ratios[sp] for sp in split_names
        }

        cur_counts: dict[str, Counter[str]] = {sp: Counter() for sp in split_names}
        cur_totals: dict[str, int] = {sp: 0 for sp in split_names}
        cur_speakers: dict[str, int] = {sp: 0 for sp in split_names}
        speaker_to_split: dict[str, str] = {}

        for spk_idx, spk in enumerate(speakers):
            spk_recs = by_speaker[spk]
            spk_emo_counts = Counter(r.emotion for r in spk_recs)
            remaining_speakers = len(speakers) - spk_idx
            under_min_splits = [
                sp for sp in split_names if cur_speakers[sp] < min_speakers_req[sp]
            ]
            total_deficit = sum(
                max(0, min_speakers_req[sp] - cur_speakers[sp]) for sp in split_names
            )

            # Ensure every split meets its minimum speaker quota before remaining speakers run out.
            if under_min_splits and remaining_speakers <= total_deficit:
                candidate_splits = under_min_splits
            else:
                candidate_splits = split_names

            best_split = candidate_splits[0]
            best_score = math.inf
            for sp in candidate_splits:
                # Score measures deficit reduction + overshoot penalty across emotions and total.
                score = 0.0
                for emo in emotions:
                    tgt = max(target_counts[sp][emo], 1e-6)
                    new_cnt = cur_counts[sp][emo] + spk_emo_counts[emo]
                    old_cnt = cur_counts[sp][emo]
                    score += ((new_cnt - tgt) ** 2 - (old_cnt - tgt) ** 2) / tgt
                tot_tgt = max(target_totals[sp], 1e-6)
                new_tot = cur_totals[sp] + len(spk_recs)
                old_tot = cur_totals[sp]
                score += ((new_tot - tot_tgt) ** 2 - (old_tot - tot_tgt) ** 2) / tot_tgt
                if score < best_score:
                    best_score = score
                    best_split = sp

            speaker_to_split[spk] = best_split
            cur_counts[best_split].update(spk_emo_counts)
            cur_totals[best_split] += len(spk_recs)
            cur_speakers[best_split] += 1

        for rec in group_records:
            rec.split = speaker_to_split[rec.speaker_id]
            assigned.append(rec)

    assigned.sort(key=lambda r: (r.split, r.language, r.corpus, r.utterance_id))
    validate_speaker_disjoint(assigned)
    return assigned


def validate_speaker_disjoint(records: list[UtteranceRecord]) -> None:
    """Raise ValueError if any speaker appears in more than one split."""
    speaker_splits: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        if not rec.split:
            raise ValueError(f"Record {rec.utterance_id} has empty split assignment")
        speaker_splits[rec.speaker_id].add(rec.split)

    leaks = {spk: sorted(sps) for spk, sps in speaker_splits.items() if len(sps) > 1}
    if leaks:
        sample = list(leaks.items())[:5]
        raise ValueError(
            f"Speaker leakage detected across splits ({len(leaks)} speakers): {sample}"
        )


def build_summary(
    records: list[UtteranceRecord],
    drop_stats_by_corpus: dict[str, dict[str, int]] | None = None,
    cap_stats: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Build a structured summary dictionary for ``summary.json`` and terminal reporting."""
    by_language: dict[str, dict[str, Any]] = {}
    by_corpus: dict[str, dict[str, Any]] = {}
    by_split: Counter[str] = Counter()
    by_emotion: Counter[str] = Counter()

    lang_groups: dict[str, list[UtteranceRecord]] = defaultdict(list)
    corpus_groups: dict[str, list[UtteranceRecord]] = defaultdict(list)

    for rec in records:
        lang_groups[rec.language].append(rec)
        corpus_groups[rec.corpus].append(rec)
        by_split[rec.split] += 1
        by_emotion[rec.emotion] += 1

    for lang, grp in sorted(lang_groups.items()):
        split_emo: dict[str, dict[str, int]] = {}
        split_speakers: dict[str, int] = {}
        for sp in ("train", "val", "test"):
            sp_recs = [r for r in grp if r.split == sp]
            if sp_recs:
                split_emo[sp] = dict(sorted(Counter(r.emotion for r in sp_recs).items()))
                split_speakers[sp] = len({r.speaker_id for r in sp_recs})
        by_language[lang] = {
            "total": len(grp),
            "unique_speakers": len({r.speaker_id for r in grp}),
            "emotions": dict(sorted(Counter(r.emotion for r in grp).items())),
            "splits": split_emo,
            "speakers_per_split": split_speakers,
        }

    for corpus, grp in sorted(corpus_groups.items()):
        by_corpus[corpus] = {
            "language": grp[0].language,
            "total": len(grp),
            "unique_speakers": len({r.speaker_id for r in grp}),
            "emotions": dict(sorted(Counter(r.emotion for r in grp).items())),
            "splits": dict(sorted(Counter(r.split for r in grp).items())),
        }

    # Verify disjointness explicitly for report metadata.
    speaker_splits: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        speaker_splits[rec.speaker_id].add(rec.split)
    overlap_count = sum(1 for sps in speaker_splits.values() if len(sps) > 1)

    return {
        "total_utterances": len(records),
        "total_unique_speakers": len(speaker_splits),
        "speaker_disjoint": overlap_count == 0,
        "speaker_overlap_count": overlap_count,
        "by_split": dict(sorted(by_split.items())),
        "by_emotion": dict(sorted(by_emotion.items())),
        "by_language": by_language,
        "by_corpus": by_corpus,
        "drop_stats": drop_stats_by_corpus or {},
        "cap_stats": cap_stats or {},
    }

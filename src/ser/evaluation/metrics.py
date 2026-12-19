"""Balanced classification metrics (UAR, Macro-F1, WA) grouped by language and condition."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
) -> dict[str, Any]:
    """Compute UAR, Macro-F1, WA, per-class stats, and confusion matrix over string labels."""
    n = len(y_true)
    if len(y_pred) != n:
        raise ValueError(f"y_true ({n}) and y_pred ({len(y_pred)}) must have equal length")

    label_list = [str(lbl) for lbl in labels]
    idx_map = {lbl: i for i, lbl in enumerate(label_list)}
    k = len(label_list)
    cm = [[0 for _ in range(k)] for _ in range(k)]

    correct = 0
    for yt, yp in zip(y_true, y_pred, strict=True):
        if yt == yp:
            correct += 1
        if yt in idx_map and yp in idx_map:
            cm[idx_map[yt]][idx_map[yp]] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    recalls: list[float] = []
    f1s: list[float] = []

    for i, lbl in enumerate(label_list):
        tp = cm[i][i]
        fn = sum(cm[i][j] for j in range(k) if j != i)
        fp = sum(cm[j][i] for j in range(k) if j != i)
        support = tp + fn
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(support) if support > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "support": support,
        }
        if support > 0:
            recalls.append(rec)
            f1s.append(f1)

    uar = sum(recalls) / float(len(recalls)) if recalls else 0.0
    macro_f1 = sum(f1s) / float(len(f1s)) if f1s else 0.0
    wa = correct / float(n) if n > 0 else 0.0

    return {
        "uar": round(uar, 6),
        "macro_f1": round(macro_f1, 6),
        "wa": round(wa, 6),
        "support": n,
        "per_class": per_class,
        "confusion_matrix": cm,
        "labels": label_list,
    }


def _compact_metrics(full: dict[str, Any]) -> dict[str, float | int]:
    return {
        "uar": full["uar"],
        "macro_f1": full["macro_f1"],
        "wa": full["wa"],
        "support": full["support"],
    }


def evaluate_multitask_predictions(
    predictions: Sequence[dict[str, Any]],
    emotion_labels: Sequence[str],
    language_labels: Sequence[str],
    efficiency: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate Model 1 (and Model 2/3) predictions across languages, conditions, and errors."""
    if not predictions:
        raise ValueError("Cannot evaluate an empty predictions sequence")

    emo_labels = [str(x) for x in emotion_labels]
    lang_labels = [str(x) for x in language_labels]

    emo_true = [str(p["emotion_true"]) for p in predictions]
    emo_pred = [str(p["emotion_pred"]) for p in predictions]
    lang_true = [str(p["language_true"]) for p in predictions]
    lang_pred = [str(p["language_pred"]) for p in predictions]

    overall_emotion = compute_classification_metrics(emo_true, emo_pred, emo_labels)
    overall_language = compute_classification_metrics(lang_true, lang_pred, lang_labels)

    by_lang_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cond_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_lang_cond_rows: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for row in predictions:
        lang = str(row.get("language") or row.get("language_true"))
        cond = str(row.get("condition") or "clean")
        by_lang_rows[lang].append(row)
        by_cond_rows[cond].append(row)
        by_lang_cond_rows[lang][cond].append(row)

    by_language: dict[str, dict[str, Any]] = {}
    for lang, grp in sorted(by_lang_rows.items()):
        e_m = compute_classification_metrics(
            [str(r["emotion_true"]) for r in grp],
            [str(r["emotion_pred"]) for r in grp],
            emo_labels,
        )
        lang_acc = sum(
            1 for r in grp if str(r["language_true"]) == str(r["language_pred"])
        ) / float(len(grp))
        by_language[lang] = {
            **_compact_metrics(e_m),
            "lang_acc": round(lang_acc, 6),
        }

    by_condition: dict[str, dict[str, Any]] = {}
    for cond, grp in sorted(by_cond_rows.items()):
        e_m = compute_classification_metrics(
            [str(r["emotion_true"]) for r in grp],
            [str(r["emotion_pred"]) for r in grp],
            emo_labels,
        )
        lang_acc = sum(
            1 for r in grp if str(r["language_true"]) == str(r["language_pred"])
        ) / float(len(grp))
        by_condition[cond] = {
            **_compact_metrics(e_m),
            "lang_acc": round(lang_acc, 6),
        }

    by_language_and_condition: dict[str, dict[str, dict[str, float | int]]] = {}
    for lang, cond_map in sorted(by_lang_cond_rows.items()):
        by_language_and_condition[lang] = {}
        for cond, grp in sorted(cond_map.items()):
            e_m = compute_classification_metrics(
                [str(r["emotion_true"]) for r in grp],
                [str(r["emotion_pred"]) for r in grp],
                emo_labels,
            )
            by_language_and_condition[lang][cond] = _compact_metrics(e_m)

    # Clean vs Corrupted robustness summary
    clean_uar = by_condition.get("clean", {}).get("uar")
    corrupted_uars = [
        float(info["uar"]) for cond, info in by_condition.items() if cond != "clean"
    ]
    if clean_uar is not None and corrupted_uars:
        mean_corr = sum(corrupted_uars) / float(len(corrupted_uars))
        abs_drop = float(clean_uar) - mean_corr
        rel_drop_pct = (abs_drop / float(clean_uar) * 100.0) if float(clean_uar) > 0 else 0.0
        robustness_summary: dict[str, float | None] = {
            "clean_uar": round(float(clean_uar), 6),
            "mean_corrupted_uar": round(mean_corr, 6),
            "absolute_drop": round(abs_drop, 6),
            "relative_drop_pct": round(rel_drop_pct, 2),
        }
    else:
        robustness_summary = {
            "clean_uar": round(float(clean_uar), 6) if clean_uar is not None else None,
            "mean_corrupted_uar": None,
            "absolute_drop": None,
            "relative_drop_pct": None,
        }

    # Language-conditioned emotion accuracy (tracks error propagation across Model 1 & Model 2)
    lang_ok = [r for r in predictions if str(r["language_true"]) == str(r["language_pred"])]
    lang_err = [r for r in predictions if str(r["language_true"]) != str(r["language_pred"])]
    lang_conditioned_emotion: dict[str, Any] = {
        "when_lang_correct": _compact_metrics(
            compute_classification_metrics(
                [str(r["emotion_true"]) for r in lang_ok],
                [str(r["emotion_pred"]) for r in lang_ok],
                emo_labels,
            )
        )
        if lang_ok
        else None,
        "when_lang_wrong": _compact_metrics(
            compute_classification_metrics(
                [str(r["emotion_true"]) for r in lang_err],
                [str(r["emotion_pred"]) for r in lang_err],
                emo_labels,
            )
        )
        if lang_err
        else None,
    }

    return {
        "total_samples": len(predictions),
        "overall_emotion": overall_emotion,
        "overall_language": overall_language,
        "by_language": by_language,
        "by_condition": by_condition,
        "by_language_and_condition": by_language_and_condition,
        "robustness_summary": robustness_summary,
        "lang_conditioned_emotion": lang_conditioned_emotion,
        "efficiency": dict(efficiency or {}),
    }

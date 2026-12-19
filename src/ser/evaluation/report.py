"""Prediction CSV serialization and Markdown report generation for IS2 thesis tables."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path
from typing import Any

PREDICTION_COLUMNS: tuple[str, ...] = (
    "utterance_id",
    "language",
    "condition",
    "emotion_true",
    "emotion_pred",
    "language_true",
    "language_pred",
    "emotion_conf",
    "language_conf",
)


def write_predictions_csv(path: str | Path, predictions: Iterable[dict[str, Any]]) -> int:
    """Write per-utterance prediction rows to CSV. Returns row count."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(PREDICTION_COLUMNS))
        writer.writeheader()
        for row in predictions:
            clean = {}
            for col in PREDICTION_COLUMNS:
                val = row.get(col, "")
                if isinstance(val, float):
                    clean[col] = f"{val:.6f}"
                else:
                    clean[col] = "" if val is None else str(val)
            writer.writerow(clean)
            count += 1
    return count


def read_predictions_csv(path: str | Path) -> list[dict[str, Any]]:
    """Read per-utterance predictions back from CSV for offline Mac re-scoring."""
    in_path = Path(path)
    rows: list[dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            item: dict[str, Any] = dict(raw)
            for float_col in ("emotion_conf", "language_conf"):
                txt = (raw.get(float_col) or "").strip()
                item[float_col] = float(txt) if txt else None
            rows.append(item)
    return rows


def _pct(val: float | None) -> str:
    if val is None:
        return "-"
    return f"{float(val) * 100.0:.2f}%"


def render_markdown_report(report: dict[str, Any], title: str = "SER Evaluation Report") -> str:
    """Render structured evaluation report dict into thesis-ready Markdown tables."""
    oe = report["overall_emotion"]
    ol = report["overall_language"]
    rob = report.get("robustness_summary") or {}
    eff = report.get("efficiency") or {}

    lines = [
        f"# {title}",
        "",
        "## 1. Overall Summary",
        "",
        "| Metric | Value |",
        "| :--- | :---: |",
        f"| Total Evaluated Samples | {report['total_samples']} |",
        f"| Emotion UAR (Primary) | **{_pct(oe['uar'])}** |",
        f"| Emotion Macro-F1 | **{_pct(oe['macro_f1'])}** |",
        f"| Emotion WA (Accuracy) | {_pct(oe['wa'])} |",
        f"| Language Accuracy (WA) | {_pct(ol['wa'])} |",
        f"| Language Macro-F1 | {_pct(ol['macro_f1'])} |",
    ]

    if rob.get("clean_uar") is not None and rob.get("mean_corrupted_uar") is not None:
        lines.extend(
            [
                f"| Clean Emotion UAR | {_pct(rob['clean_uar'])} |",
                f"| Mean Corrupted Emotion UAR | {_pct(rob['mean_corrupted_uar'])} |",
                f"| Relative Robustness Drop | {rob['relative_drop_pct']:.2f}% |",
            ]
        )

    # Per-language table
    lines.extend(
        [
            "",
            "## 2. Per-Language Performance",
            "",
            "| Language | Support | Emotion UAR | Emotion Macro-F1 | Emotion WA | Lang Acc |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for lang, info in sorted((report.get("by_language") or {}).items()):
        lines.append(
            f"| `{lang}` | {info['support']} | {_pct(info['uar'])} | "
            f"{_pct(info['macro_f1'])} | {_pct(info['wa'])} | {_pct(info['lang_acc'])} |"
        )

    # Per-condition table
    lines.extend(
        [
            "",
            "## 3. Per-Condition Performance",
            "",
            "| Condition | Support | Emotion UAR | Emotion Macro-F1 | Emotion WA | Lang Acc |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for cond, info in sorted((report.get("by_condition") or {}).items()):
        lines.append(
            f"| `{cond}` | {info['support']} | {_pct(info['uar'])} | "
            f"{_pct(info['macro_f1'])} | {_pct(info['wa'])} | {_pct(info['lang_acc'])} |"
        )

    # 2D Language x Condition UAR Matrix
    mat = report.get("by_language_and_condition") or {}
    all_conds = sorted({c for cmap in mat.values() for c in cmap})
    if mat and all_conds:
        header = "| Language | " + " | ".join(f"`{c}`" for c in all_conds) + " |"
        sep = "| :--- | " + " | ".join(":---:" for _ in all_conds) + " |"
        lines.extend(["", "## 4. Language x Condition Emotion UAR Matrix", "", header, sep])
        for lang, cmap in sorted(mat.items()):
            cells = [_pct(cmap[c]["uar"]) if c in cmap else "-" for c in all_conds]
            lines.append(f"| `{lang}` | " + " | ".join(cells) + " |")

    # Error propagation / language-conditioned breakdown
    lce = report.get("lang_conditioned_emotion") or {}
    ok_m = lce.get("when_lang_correct")
    err_m = lce.get("when_lang_wrong")
    if ok_m or err_m:
        lines.extend(
            [
                "",
                "## 5. Emotion Performance Conditioned on Language Prediction",
                "",
                "| Subset | Support | Emotion UAR | Emotion Macro-F1 | Emotion WA |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        if ok_m:
            lines.append(
                f"| Language Correct | {ok_m['support']} | {_pct(ok_m['uar'])} | "
                f"{_pct(ok_m['macro_f1'])} | {_pct(ok_m['wa'])} |"
            )
        if err_m:
            lines.append(
                f"| Language Wrong | {err_m['support']} | {_pct(err_m['uar'])} | "
                f"{_pct(err_m['macro_f1'])} | {_pct(err_m['wa'])} |"
            )

    if eff:
        lines.extend(
            [
                "",
                "## 6. Model Efficiency",
                "",
                "| Metric | Value |",
                "| :--- | :---: |",
            ]
        )
        for key, val in sorted(eff.items()):
            lines.append(f"| `{key}` | {val} |")

    lines.append("")
    return "\n".join(lines)

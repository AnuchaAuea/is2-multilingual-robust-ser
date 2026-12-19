from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ser.evaluation import (
    compute_classification_metrics,
    evaluate_multitask_predictions,
    read_predictions_csv,
    render_markdown_report,
    write_predictions_csv,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EMOTIONS = ["neutral", "happy", "sad", "angry"]
LANGUAGES = ["th", "zh", "ja", "ko", "en"]


def test_compute_classification_metrics_imbalanced_uar_vs_wa() -> None:
    y_true = ["neutral"] * 7 + ["happy", "sad", "angry"]
    y_pred = ["neutral"] * 10
    m = compute_classification_metrics(y_true, y_pred, EMOTIONS)
    assert m["wa"] == pytest.approx(0.7)
    assert m["uar"] == pytest.approx(0.25)
    assert m["support"] == 10
    assert m["confusion_matrix"][0][0] == 7
    assert m["per_class"]["angry"]["recall"] == pytest.approx(0.0)


def test_evaluate_multitask_predictions_groups_and_robustness() -> None:
    preds = []
    # Clean condition: 100% emotion & language accuracy across all 5 languages
    for lang in LANGUAGES:
        for emo in EMOTIONS:
            preds.append(
                {
                    "utterance_id": f"{lang}_{emo}_clean",
                    "language": lang,
                    "condition": "clean",
                    "emotion_true": emo,
                    "emotion_pred": emo,
                    "language_true": lang,
                    "language_pred": lang,
                    "emotion_conf": 0.95,
                    "language_conf": 0.99,
                }
            )
    # Corrupted condition (noise_0db): 50% emotion UAR (only neutral & happy right), 80% lang acc
    for lang in LANGUAGES:
        for emo in EMOTIONS:
            emo_pred = emo if emo in ("neutral", "happy") else "neutral"
            lang_pred = lang if lang != "ko" else "ja"
            preds.append(
                {
                    "utterance_id": f"{lang}_{emo}_noise0",
                    "language": lang,
                    "condition": "noise_0db",
                    "emotion_true": emo,
                    "emotion_pred": emo_pred,
                    "language_true": lang,
                    "language_pred": lang_pred,
                    "emotion_conf": 0.60,
                    "language_conf": 0.70,
                }
            )

    report = evaluate_multitask_predictions(
        predictions=preds,
        emotion_labels=EMOTIONS,
        language_labels=LANGUAGES,
        efficiency={"params_total": 315_000_000, "avg_inference_ms": 14.5},
    )
    assert report["total_samples"] == 40
    assert report["by_condition"]["clean"]["uar"] == pytest.approx(1.0)
    assert report["by_condition"]["noise_0db"]["uar"] == pytest.approx(0.5)
    assert report["robustness_summary"]["clean_uar"] == pytest.approx(1.0)
    assert report["robustness_summary"]["mean_corrupted_uar"] == pytest.approx(0.5)
    assert report["robustness_summary"]["relative_drop_pct"] == pytest.approx(50.0)
    assert set(report["by_language"].keys()) == set(LANGUAGES)
    assert report["by_language_and_condition"]["th"]["clean"]["uar"] == pytest.approx(1.0)
    assert report["lang_conditioned_emotion"]["when_lang_wrong"]["support"] == 4

    md = render_markdown_report(report, title="Synthetic Model 1 Eval")
    assert "# Synthetic Model 1 Eval" in md
    assert "Language x Condition Emotion UAR Matrix" in md
    assert "Relative Robustness Drop | 50.00%" in md
    assert "`avg_inference_ms` | 14.5" in md


def test_evaluate_cli_offline_predictions_csv_and_dry_run(tmp_path: Path) -> None:
    pred_csv = tmp_path / "predictions.csv"
    sample_preds = [
        {
            "utterance_id": f"u_{i}",
            "language": lang,
            "condition": cond,
            "emotion_true": emo,
            "emotion_pred": emo if cond == "clean" else "neutral",
            "language_true": lang,
            "language_pred": lang,
            "emotion_conf": 0.85,
            "language_conf": 0.95,
        }
        for i, (lang, cond, emo) in enumerate(
            [
                ("th", "clean", "happy"),
                ("th", "clean", "sad"),
                ("en", "clean", "angry"),
                ("en", "clean", "neutral"),
                ("th", "telephony_8k", "happy"),
                ("en", "telephony_8k", "angry"),
            ]
        )
    ]
    assert write_predictions_csv(pred_csv, sample_preds) == 6
    loaded = read_predictions_csv(pred_csv)
    assert len(loaded) == 6
    assert loaded[0]["emotion_conf"] == pytest.approx(0.85)

    out_dir = tmp_path / "eval_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/evaluate.py"),
            "--config",
            str(REPO_ROOT / "configs/experiments/model1_clean.yaml"),
            "--predictions-csv",
            str(pred_csv),
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Overall Emotion: UAR=" in proc.stdout
    assert "Robustness: Clean UAR=100.00%" in proc.stdout

    report_json = json.loads((out_dir / "eval_report.json").read_text(encoding="utf-8"))
    assert report_json["total_samples"] == 6
    assert (out_dir / "eval_report.md").is_file()

    dry = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/evaluate.py"),
            "--config",
            str(REPO_ROOT / "configs/experiments/model1_robust.yaml"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, dry.stderr
    assert json.loads(dry.stdout)["experiment"]["name"] == "model1_multitask_robust"

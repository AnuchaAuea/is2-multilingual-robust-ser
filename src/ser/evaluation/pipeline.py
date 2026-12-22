"""Model 2 pipeline: language ID routes each clip to a per-language emotion expert.

GPU work (``score_pipeline``) stores raw probabilities once. Routing, selection on validation and
reporting are NumPy-only, so they can be repeated on the Mac from the saved ``.npz`` files.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ser.data import ManifestAudioDataset
from ser.evaluation.inference import WINDOW_MODES, load_model, run_inference
from ser.evaluation.metrics import compute_classification_metrics, evaluate_multitask_predictions
from ser.evaluation.report import render_markdown_report, write_predictions_csv

# Simplest first: a later candidate must be strictly better on validation to be chosen.
CANDIDATES = tuple((windows, routing) for windows in WINDOW_MODES for routing in ("hard", "soft"))


@dataclass
class PipelineScores:
    """Raw pipeline outputs for one split. Experts that were not run for a row are NaN."""

    utterance_ids: list[str]
    conditions: list[str]
    languages: list[str]
    emotions: list[str]
    language_labels: list[str]
    emotion_labels: list[str]
    language_probs: dict[str, np.ndarray]  # window mode -> (rows, languages)
    expert_probs: dict[str, np.ndarray]  # window mode -> (rows, languages, emotions)

    def save(self, path: str | Path) -> None:
        arrays: dict[str, Any] = {
            key: np.asarray(value) for key, value in asdict(self).items() if isinstance(value, list)
        }
        for mode in WINDOW_MODES:
            arrays[f"language_probs_{mode}"] = self.language_probs[mode].astype(np.float32)
            arrays[f"expert_probs_{mode}"] = self.expert_probs[mode].astype(np.float32)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> PipelineScores:
        with np.load(path, allow_pickle=False) as data:
            lists = {k: data[k].tolist() for k in data.files if "_probs_" not in k}
            return cls(
                **lists,
                language_probs={m: data[f"language_probs_{m}"] for m in WINDOW_MODES},
                expert_probs={m: data[f"expert_probs_{m}"] for m in WINDOW_MODES},
            )


def route(
    language_probs: np.ndarray,
    expert_probs: np.ndarray,
    routing: str,
    true_language: np.ndarray | None = None,
) -> np.ndarray:
    """Combine expert outputs into ``(rows, emotions)`` probabilities.

    ``hard`` trusts the top language, ``soft`` averages experts weighted by language
    probability, and ``oracle`` uses the true language (an upper bound, not a usable system).
    """
    rows = np.arange(language_probs.shape[0])
    if routing == "soft":
        available = ~np.isnan(expert_probs).any(axis=2)
        weights = np.where(available, language_probs, 0.0)
        total = weights.sum(axis=1, keepdims=True)
        if np.any(total <= 0.0):
            raise ValueError("Some rows have no expert output to combine")
        return (np.nan_to_num(expert_probs) * (weights / total)[:, :, None]).sum(axis=1)
    if routing == "hard":
        chosen = language_probs.argmax(axis=1)
    elif routing == "oracle":
        if true_language is None:
            raise ValueError("Oracle routing requires the true language")
        chosen = np.asarray(true_language)
    else:
        raise ValueError(f"Unknown routing {routing!r}; expected 'hard', 'soft' or 'oracle'")
    out = expert_probs[rows, chosen]
    if np.isnan(out).any():
        raise ValueError(f"{routing} routing needs expert outputs that were not computed")
    return out


def predict(scores: PipelineScores, windows: str, routing: str) -> list[dict[str, Any]]:
    """Return prediction rows in the same format as Model 1."""
    lang = scores.language_probs[windows]
    true_idx = np.array([scores.language_labels.index(x) for x in scores.languages])
    emo = route(lang, scores.expert_probs[windows], routing, true_language=true_idx)
    return [
        {
            "utterance_id": scores.utterance_ids[i],
            "language": scores.languages[i],
            "condition": scores.conditions[i],
            "emotion_true": scores.emotions[i],
            "emotion_pred": scores.emotion_labels[int(emo[i].argmax())],
            "language_true": scores.languages[i],
            "language_pred": scores.language_labels[int(lang[i].argmax())],
            "emotion_conf": float(emo[i].max()),
            "language_conf": float(lang[i].max()),
        }
        for i in range(len(scores.utterance_ids))
    ]


def _uar(rows: list[dict[str, Any]], labels: list[str]) -> float | None:
    if not rows:
        return None
    metrics = compute_classification_metrics(
        [r["emotion_true"] for r in rows], [r["emotion_pred"] for r in rows], labels
    )
    return float(metrics["uar"])


def summarize(
    predictions: list[dict[str, Any]], emotion_labels: list[str]
) -> dict[str, float | None]:
    """Emotion UAR on all, clean and corrupted rows, plus language accuracy."""
    clean = _uar([r for r in predictions if r["condition"] == "clean"], emotion_labels)
    corrupted = _uar([r for r in predictions if r["condition"] != "clean"], emotion_labels)
    parts = [x for x in (clean, corrupted) if x is not None]
    correct = sum(r["language_true"] == r["language_pred"] for r in predictions)
    return {
        "emotion_uar": _uar(predictions, emotion_labels),
        "clean_uar": clean,
        "corrupted_uar": corrupted,
        "selection_score": sum(parts) / len(parts),
        "language_acc": correct / len(predictions),
    }


def select_on_validation(
    val: PipelineScores,
) -> tuple[tuple[str, str], dict[tuple[str, str], dict[str, float | None]]]:
    """Pick window mode and routing by mean clean/corrupted UAR on validation only."""
    results = {c: summarize(predict(val, *c), val.emotion_labels) for c in CANDIDATES}
    best = CANDIDATES[0]
    for candidate in CANDIDATES[1:]:
        if results[candidate]["selection_score"] > results[best]["selection_score"] + 1e-9:
            best = candidate
    return best, results


def write_pipeline_report(
    val: PipelineScores,
    test: PipelineScores,
    output_dir: str | Path,
    efficiency: dict[str, Any] | None = None,
    title: str = "model2_pipeline",
) -> dict[str, Any]:
    """Select on validation, score the test split and write the standard report files."""
    (windows, routing), val_results = select_on_validation(val)
    predictions = predict(test, windows, routing)
    report = evaluate_multitask_predictions(
        predictions,
        test.emotion_labels,
        test.language_labels,
        efficiency={**(efficiency or {}), "windows": windows, "routing": routing},
    )
    table = []
    for candidate in (*CANDIDATES, *((mode, "oracle") for mode in WINDOW_MODES)):
        val_result = val_results.get(candidate)
        table.append(
            {
                "windows": candidate[0],
                "routing": candidate[1],
                "selected": candidate == (windows, routing),
                "val_score": val_result["selection_score"] if val_result else None,
                **summarize(predict(test, *candidate), test.emotion_labels),
            }
        )
    report["routing_comparison"] = table

    def pct(value: float | None) -> str:
        return "-" if value is None else f"{value * 100.0:.2f}%"

    lines = [
        "",
        "## 7. Routing Comparison (test)",
        "",
        "The selected row was chosen on validation. Oracle uses the true language and is only an "
        "upper bound; its gap to `hard` is the cost of language ID errors.",
        "",
        "| Windows | Routing | Val score | Emotion UAR | Clean | Corrupted | Lang Acc |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in table:
        name = f"**{row['routing']}** (selected)" if row["selected"] else row["routing"]
        lines.append(
            f"| {row['windows']} | {name} | {pct(row['val_score'])} | "
            f"{pct(row['emotion_uar'])} | {pct(row['clean_uar'])} | "
            f"{pct(row['corrupted_uar'])} | {pct(row['language_acc'])} |"
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_predictions_csv(out_dir / "predictions.csv", predictions)
    (out_dir / "eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    markdown = render_markdown_report(report, title=f"Evaluation Report — {title}")
    (out_dir / "eval_report.md").write_text(
        markdown.rstrip("\n") + "\n" + "\n".join(lines) + "\n", encoding="utf-8"
    )
    return report


def score_pipeline(
    cfg: dict[str, Any],
    lid_checkpoint: str,
    expert_checkpoints: dict[str, str],
    datasets: dict[str, ManifestAudioDataset],
    device: Any,
    max_windows: int = 5,
    min_language_prob: float = 0.01,
) -> tuple[dict[str, PipelineScores], dict[str, Any]]:
    """Run language ID, then each expert, over every dataset with one model in memory at a time.

    An expert only runs on clips where its language is plausible (``min_language_prob``), is the
    top guess, or is the true language (needed for the oracle row).
    """
    import torch

    train_cfg = cfg.get("training") or {}
    options = {
        "device": device,
        "max_windows": max_windows,
        "batch_size": int(train_cfg.get("batch_size", 4)),
        "num_workers": int(train_cfg.get("num_workers", 2)),
    }
    languages = [str(x) for x in (cfg.get("data") or {}).get("languages") or []]
    emotions = [str(x) for x in cfg.get("labels") or []]
    missing = [lang for lang in languages if lang not in expert_checkpoints]
    if missing:
        raise ValueError(f"Missing expert checkpoints for languages: {missing}")

    def load(checkpoint: str, language: str | None) -> Any:
        loaded = load_model(cfg, checkpoint, device)
        if loaded.emotion_labels != emotions or loaded.language_labels != languages:
            raise ValueError(f"Label order in {checkpoint} does not match the config")
        if loaded.target_language != language:
            raise ValueError(
                f"{checkpoint} was trained for language {loaded.target_language!r}, "
                f"expected {language!r}"
            )
        return loaded

    lid = load(lid_checkpoint, None)
    params = [lid.model.model_summary()["params_total"]]
    size_mb = lid.size_mb
    lid_scores = {name: run_inference(lid, ds, **options) for name, ds in datasets.items()}
    del lid

    expert_probs = {
        name: {m: np.full((len(ds), len(languages), len(emotions)), np.nan) for m in WINDOW_MODES}
        for name, ds in datasets.items()
    }
    routed_ms = {name: 0.0 for name in datasets}
    for col, language in enumerate(languages):
        if device.type == "cuda":
            torch.cuda.empty_cache()
        expert = load(expert_checkpoints[language], language)
        params.append(expert.model.model_summary()["params_total"])
        size_mb += expert.size_mb
        for name, dataset in datasets.items():
            probs = lid_scores[name]["language"]
            is_true = np.array([r["language"] == language for r in dataset.rows])
            top = [probs[m].argmax(axis=1) == col for m in WINDOW_MODES]
            plausible = [probs[m][:, col] >= min_language_prob for m in WINDOW_MODES]
            wanted = np.flatnonzero(np.logical_or.reduce([is_true, *top, *plausible]))
            print(f"[Pipeline] {name}: expert {language} on {len(wanted)}/{len(dataset)} clips")
            if not len(wanted):
                continue
            out = run_inference(expert, dataset, indices=wanted.tolist(), **options)
            for mode in WINDOW_MODES:
                expert_probs[name][mode][:, col] = out["emotion"][mode]
            routed_ms[name] += out["avg_ms"] * float(top[-1].mean())
        del expert

    scores = {
        name: PipelineScores(
            utterance_ids=[r["utterance_id"] for r in ds.rows],
            conditions=[(r.get("condition") or "clean").strip().lower() for r in ds.rows],
            languages=[r["language"] for r in ds.rows],
            emotions=[r["emotion"] for r in ds.rows],
            language_labels=languages,
            emotion_labels=emotions,
            language_probs=lid_scores[name]["language"],
            expert_probs=expert_probs[name],
        )
        for name, ds in datasets.items()
    }
    last = list(datasets)[-1]
    efficiency = {
        "backbone": str((cfg.get("model") or {}).get("backbone", "")),
        "params_total": int(sum(params)),
        "params_active_hard_routing": int(params[0] + max(params[1:])),
        "checkpoint_size_mb": round(size_mb, 2),
        "avg_inference_ms_hard_routing_all_windows": round(
            lid_scores[last]["avg_ms"] + routed_ms[last], 2
        ),
        "max_windows": int(max_windows),
        "device": str(device),
    }
    return scores, efficiency

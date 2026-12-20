from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ser.models import MultiTaskSERConfig
from ser.training import (
    EarlyStoppingState,
    compute_class_weights,
    compute_class_weights_from_manifest,
    compute_corpus_sample_weights,
    cosine_lr_multiplier,
    quick_epoch_metrics,
    staged_cosine_lr_multiplier,
    tune_logit_prior_tau,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LABELS = ["neutral", "happy", "sad", "angry"]


def test_compute_class_weights_modes() -> None:
    counts = {"neutral": 200, "happy": 100, "sad": 50, "angry": 50}
    w_none = compute_class_weights(counts, LABELS, mode="none")
    assert w_none == [1.0, 1.0, 1.0, 1.0]

    w_inv = compute_class_weights(counts, LABELS, mode="inverse_freq")
    assert w_inv[0] == pytest.approx(0.5)
    assert w_inv[1] == pytest.approx(1.0)
    assert w_inv[2] == pytest.approx(2.0)
    assert w_inv[3] == pytest.approx(2.0)

    w_eff = compute_class_weights(counts, LABELS, mode="effective_num", beta=0.99)
    assert len(w_eff) == 4
    assert sum(w_eff) / 4.0 == pytest.approx(1.0)
    assert w_eff[3] > w_eff[1] > w_eff[0]

    with pytest.raises(ValueError, match="zero-count"):
        compute_class_weights({"neutral": 10}, LABELS, mode="inverse_freq")


def test_compute_class_weights_on_real_train_manifest() -> None:
    train_csv = REPO_ROOT / "data/manifests/multilingual_5lang/train.csv"
    if not train_csv.is_file():
        pytest.skip("Real train.csv not built yet")

    weights, counts = compute_class_weights_from_manifest(
        train_csv,
        labels=LABELS,
        mode="inverse_freq",
    )
    w_map = dict(zip(LABELS, weights, strict=True))
    assert counts["neutral"] > counts["happy"] > max(counts["sad"], counts["angry"])
    assert min(w_map["sad"], w_map["angry"]) > w_map["happy"] > w_map["neutral"]
    # Verify exact inverse-frequency ordering matches actual train counts
    ordered_by_count = sorted(LABELS, key=lambda lbl: counts[lbl])
    assert [w_map[lbl] for lbl in ordered_by_count] == sorted(weights, reverse=True)


def test_cosine_lr_multiplier_warmup_and_decay() -> None:
    assert cosine_lr_multiplier(0, warmup_steps=10, total_steps=100) == pytest.approx(0.1)
    assert cosine_lr_multiplier(9, warmup_steps=10, total_steps=100) == pytest.approx(1.0)
    mid = cosine_lr_multiplier(55, warmup_steps=10, total_steps=100, min_lr_ratio=0.05)
    assert 0.45 < mid < 0.6
    end = cosine_lr_multiplier(100, warmup_steps=10, total_steps=100, min_lr_ratio=0.05)
    assert end == pytest.approx(0.05)


def test_staged_cosine_lr_multiplier_freezes_then_warms_up() -> None:
    # Frozen during Stage 1 (steps 0..19)
    assert staged_cosine_lr_multiplier(0, start_step=20, warmup_steps=10, total_steps=100) == 0.0
    assert staged_cosine_lr_multiplier(19, start_step=20, warmup_steps=10, total_steps=100) == 0.0
    # Fresh linear warmup starts at step 20 and peaks at step 29
    assert staged_cosine_lr_multiplier(
        20, start_step=20, warmup_steps=10, total_steps=100
    ) == pytest.approx(0.1)
    assert staged_cosine_lr_multiplier(
        29, start_step=20, warmup_steps=10, total_steps=100
    ) == pytest.approx(1.0)
    # Cosine decay reaches min_lr_ratio at total_steps
    assert staged_cosine_lr_multiplier(
        100, start_step=20, warmup_steps=10, total_steps=100, min_lr_ratio=0.05
    ) == pytest.approx(0.05)
    # When start_step=0, matches cosine_lr_multiplier identically
    for s in (0, 5, 9, 50, 100):
        assert staged_cosine_lr_multiplier(s, 0, 10, 100) == pytest.approx(
            cosine_lr_multiplier(s, 10, 100)
        )


def test_early_stopping_state_tracks_best_and_stops() -> None:
    es = EarlyStoppingState(patience=3, min_delta=0.001, mode="max")
    assert es.update(0.50, epoch=1) == (True, False)
    assert es.update(0.55, epoch=2) == (True, False)
    assert es.update(0.5505, epoch=3) == (False, False)  # below min_delta
    assert es.update(0.54, epoch=4) == (False, False)
    assert es.update(0.53, epoch=5) == (False, True)
    assert es.best_epoch == 2
    assert es.best_score == pytest.approx(0.55)


def test_quick_epoch_metrics_balanced_vs_imbalanced() -> None:
    # Majority-class predictor gets high WA (0.7) but poor UAR (0.25)
    emo_true = [0] * 7 + [1, 2, 3]
    emo_pred = [0] * 10
    lang_true = [0, 1, 2, 3, 4] * 2
    lang_pred = [0, 1, 2, 3, 4, 0, 1, 2, 3, 0]
    m = quick_epoch_metrics(emo_true, emo_pred, lang_true, lang_pred, num_emotions=4)
    assert m["emo_wa"] == pytest.approx(0.7)
    assert m["emo_uar"] == pytest.approx(0.25)
    assert m["lang_acc"] == pytest.approx(0.9)


def test_model1_configs_dry_run_and_graceful_missing_torch() -> None:
    clean_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/train.py"),
            "--config",
            str(REPO_ROOT / "configs/experiments/model1_clean.yaml"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert clean_proc.returncode == 0, clean_proc.stderr
    clean_cfg = json.loads(clean_proc.stdout)
    assert clean_cfg["experiment"]["name"] == "model1_multitask_clean"
    assert clean_cfg["augmentation"]["enabled"] is False
    assert clean_cfg["training"]["mixed_precision"] == "fp16"
    assert clean_cfg["training"]["batch_size"] == 4
    assert clean_cfg["training"]["grad_accum_steps"] == 4

    model_cfg = MultiTaskSERConfig.from_dict(clean_cfg)
    assert model_cfg.num_emotions == 4
    assert model_cfg.num_languages == 5
    assert model_cfg.gradient_checkpointing is True
    assert model_cfg.pooling == "attentive_stats"
    assert model_cfg.attn_dim == 128
    assert model_cfg.mask_time_prob == pytest.approx(0.05)
    assert model_cfg.mask_feature_prob == pytest.approx(0.05)

    with pytest.raises(ValueError, match="Unsupported pooling"):
        MultiTaskSERConfig.from_dict({"model": {"pooling": "unknown_pool"}})

    robust_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/train.py"),
            "--config",
            str(REPO_ROOT / "configs/experiments/model1_robust.yaml"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert robust_proc.returncode == 0, robust_proc.stderr
    robust_cfg = json.loads(robust_proc.stdout)
    assert robust_cfg["augmentation"]["enabled"] is True
    assert robust_cfg["loss"] == clean_cfg["loss"]
    assert clean_cfg["loss"]["lang_label_smoothing"] == pytest.approx(0.05)
    assert clean_cfg["audio"]["normalize_model_input"] is True
    assert robust_cfg["training"] == clean_cfg["training"]
    assert (
        robust_cfg["augmentation"]["noise"]["train_noise_dir"]
        != robust_cfg["augmentation"]["noise"]["eval_noise_dir"]
    )
    assert (
        robust_cfg["augmentation"]["reverb"]["train_rir_dir"]
        != robust_cfg["augmentation"]["reverb"]["eval_rir_dir"]
    )
    assert robust_cfg["augmentation"]["channel_eq"]["enabled"] is True
    assert clean_cfg["augmentation"]["channel_eq"]["enabled"] is False
    assert clean_cfg["training"]["corpus_balance_power"] == pytest.approx(0.5)
    assert clean_cfg["training"]["calibrate_logit_prior"] is True

    # Without torch installed locally, train.py should exit cleanly with an install hint
    try:
        import torch  # noqa: F401

        has_torch = True
    except ImportError:
        has_torch = False

    if not has_torch:
        no_torch = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/train.py"),
                "--config",
                str(REPO_ROOT / "configs/experiments/model1_clean.yaml"),
                "--max-samples",
                "4",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert no_torch.returncode == 1
        assert "pip install -e" in no_torch.stderr
        assert "Traceback" not in no_torch.stderr


def test_compute_corpus_sample_weights_upweights_minority_corpora() -> None:
    corpora = ["basis_en"] * 80 + ["basis_zh"] * 20
    weights = compute_corpus_sample_weights(corpora, power=0.5)
    assert len(weights) == 100
    assert sum(weights) / 100.0 == pytest.approx(1.0)
    # 4x fewer samples with power=0.5 => exactly 2x higher weight per sample
    assert weights[-1] / weights[0] == pytest.approx(2.0)

    uniform = compute_corpus_sample_weights(corpora, power=0.0)
    assert uniform == [1.0] * 100


def test_tune_logit_prior_tau_recovers_minority_recall() -> None:
    # Construct logits biased toward majority class 0 (prior 0.7 vs minority classes 0.1 each)
    train_counts = [700, 100, 100, 100]
    val_true = [0, 0, 1, 1, 2, 2, 3, 3]
    val_logits = np.array(
        [
            [2.0, 0.0, 0.0, 0.0],
            [2.2, 0.1, 0.0, 0.0],
            [1.0, 0.5, 0.0, 0.0],  # true 1, raw predicts 0
            [1.1, 0.6, 0.0, 0.0],  # true 1, raw predicts 0
            [1.0, 0.0, 0.5, 0.0],  # true 2, raw predicts 0
            [1.1, 0.0, 0.6, 0.0],  # true 2, raw predicts 0
            [1.0, 0.0, 0.0, 0.5],  # true 3, raw predicts 0
            [1.1, 0.0, 0.0, 0.6],  # true 3, raw predicts 0
        ],
        dtype=np.float64,
    )
    res = tune_logit_prior_tau(val_logits, val_true, train_counts)
    assert res["raw_val_uar"] == pytest.approx(0.25)
    assert res["tau"] > 0.0
    assert res["calibrated_val_uar"] == pytest.approx(1.0)

    # Already-perfect logits should keep tau == 0.0
    perfect_logits = np.eye(4, dtype=np.float64)[val_true] * 5.0
    res_clean = tune_logit_prior_tau(perfect_logits, val_true, train_counts)
    assert res_clean["tau"] == 0.0
    assert res_clean["calibrated_val_uar"] == pytest.approx(1.0)

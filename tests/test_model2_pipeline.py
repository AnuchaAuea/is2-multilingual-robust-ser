from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ser.audio import AudioPreprocessor, TrainAugmenter, save_wav_pcm16
from ser.data import ManifestAudioDataset, expand_validation_rows
from ser.evaluation.pipeline import (
    PipelineScores,
    predict,
    route,
    select_on_validation,
    write_pipeline_report,
)
from ser.training import (
    compute_language_sample_weights,
    ema_decay_at,
    expected_label_counts,
    macro_recall,
)
from ser.utils import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs"
LANGS = ["th", "zh", "ja", "ko", "en"]
EMOTIONS = ["neutral", "happy", "sad", "angry"]


def _noise(seconds: float, seed: int = 0) -> np.ndarray:
    return (0.1 * np.random.default_rng(seed).standard_normal(int(16000 * seconds))).astype(
        np.float32
    )


def _row(uid: str, wav: Path, condition: str = "clean", seed: str = "") -> dict[str, str]:
    return {
        "utterance_id": uid,
        "audio_path": str(wav),
        "speaker_id": "s",
        "language": "ja",
        "corpus": "basis_ja",
        "emotion": "sad",
        "condition": condition,
        "corruption_seed": seed,
    }


# --- preprocessing ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "max_windows", "expected"),
    [(0.8, 5, 1), (1.0, 5, 1), (1.4, 5, 3), (2.9, 5, 3), (3.5, 5, 5), (3.5, 3, 3), (3.5, 4, 3),
     (2.9, 1, 1)],
)
def test_windows_count_is_odd_and_capped(seconds: float, max_windows: int, expected: int) -> None:
    pre = AudioPreprocessor(max_duration_sec=1.0)
    windows = pre.windows(_noise(seconds), 16000, max_windows)
    assert len(windows) == expected
    assert [w[2] for w in windows].count(True) == 1


def test_windows_cover_start_and_end_of_clip() -> None:
    pre = AudioPreprocessor(max_duration_sec=1.0)
    clip = _noise(2.5)
    full = AudioPreprocessor(max_duration_sec=60.0)(clip, 16000)[0]
    windows = pre.windows(clip, 16000, 5)
    np.testing.assert_array_equal(windows[0][0], full[:16000])
    np.testing.assert_array_equal(windows[-1][0], full[-16000:])


@pytest.mark.parametrize("condition", ["clean", "noise_0db", "reverb", "telephony_8k"])
def test_center_window_is_identical_to_model1_input(tmp_path: Path, condition: str) -> None:
    wav = tmp_path / "a.wav"
    save_wav_pcm16(wav, _noise(2.7))
    ds = ManifestAudioDataset(
        "unused.csv", audio_cfg={"max_duration_sec": 1.0}, rows=[_row("u", wav, condition, "7")]
    )
    center = [w for w in ds.get_windows(0, 5) if w["is_center"]]
    assert len(center) == 1
    np.testing.assert_array_equal(center[0]["input_values"], ds[0]["input_values"])
    assert center[0]["condition"] == condition


# --- augmentation ----------------------------------------------------------------------------


def test_compose_augmentation_stacks_effects_and_respects_clean_prob() -> None:
    aug_cfg = load_config(CONFIGS / "augmentation/robust_compose.yaml")["augmentation"]
    clip = _noise(1.0)
    always_clean = TrainAugmenter({**aug_cfg, "clean_prob": 1.0})
    np.testing.assert_array_equal(always_clean(clip, rng=np.random.default_rng(0)), clip)

    everything = {**aug_cfg, "clean_prob": 0.0}
    for section in ("reverb", "noise", "channel_eq", "telephony"):
        everything[section] = {**aug_cfg[section], "prob": 1.0}
    called: list[str] = []
    augmenter = TrainAugmenter(everything)
    for name in ("_reverb", "_noise", "_eq", "_telephony"):
        original = getattr(augmenter, name)

        def spy(*args, _name=name, _original=original):
            called.append(_name)
            return _original(*args)

        setattr(augmenter, name, spy)
    out = augmenter(clip, rng=np.random.default_rng(0))
    assert called == ["_reverb", "_noise", "_eq", "_telephony"]
    assert out.shape == clip.shape and np.isfinite(out).all()

    with pytest.raises(ValueError, match="augmentation.mode"):
        TrainAugmenter({"mode": "stacked"})


def test_speed_perturb_changes_length_and_keeps_valid_length(tmp_path: Path) -> None:
    wav = tmp_path / "a.wav"
    save_wav_pcm16(wav, _noise(0.5))
    speed = {"enabled": True, "prob": 1.0, "range": [1.1, 1.1]}

    def load(**kwargs) -> dict:
        cfg = {"enabled": True, "mode": "compose", "clean_prob": 1.0, "speed_perturb": speed}
        return ManifestAudioDataset(
            "unused.csv", aug_cfg=cfg, rows=[_row("u", wav)], **kwargs
        )[0]

    train = load(is_train=True)
    assert train["valid_length"] == train["input_values"].shape[0] == round(8000 / 1.1)
    assert load(is_train=False)["valid_length"] == 8000  # never applied to evaluation audio


# --- validation without test leakage ---------------------------------------------------------


def test_validation_rows_are_deterministic_and_use_train_assets(tmp_path: Path) -> None:
    wav = tmp_path / "a.wav"
    save_wav_pcm16(wav, _noise(0.5))
    for split in ("train", "eval"):
        save_wav_pcm16(tmp_path / "noise" / split / f"{split}.wav", _noise(0.5, seed=len(split)))

    rows = [_row(f"u{i}", wav) for i in range(40)]
    expanded = expand_validation_rows(rows, ["noise_0db", "reverb"], base_seed=1)
    assert expanded == expand_validation_rows(rows, ["noise_0db", "reverb"], base_seed=1)
    assert [r["condition"] for r in expanded[:40]] == ["clean"] * 40
    assert {r["condition"] for r in expanded[40:]} == {"noise_0db", "reverb"}
    assert expand_validation_rows(rows, []) == rows

    aug_cfg = {"noise": {"noise_dir": str(tmp_path / "noise")}}
    val = ManifestAudioDataset("x.csv", aug_cfg=aug_cfg, rows=rows, condition_assets="train")
    test = ManifestAudioDataset("x.csv", aug_cfg=aug_cfg, rows=rows)
    assert [p.name for p in val._eval_noise_files] == ["train.wav"]
    assert [p.name for p in test._eval_noise_files] == ["eval.wav"]


# --- sampling --------------------------------------------------------------------------------


def test_language_sample_weights_control_language_share() -> None:
    rows = (
        [{"language": "ja", "corpus": "basis_ja", "emotion": "sad"}] * 10
        + [{"language": "zh", "corpus": "basis_zh", "emotion": "happy"}] * 5
        + [{"language": "zh", "corpus": "esd_zh", "emotion": "angry"}] * 20
        + [{"language": "en", "corpus": "basis_en", "emotion": "neutral"}] * 40
    )

    def share(weights: list[float], key: str, value: str) -> float:
        return sum(w for r, w in zip(rows, weights, strict=True) if r[key] == value)

    focused = compute_language_sample_weights(rows, target_language="ja", other_language_ratio=0.25)
    assert sum(focused) == pytest.approx(1.0)
    assert share(focused, "language", "ja") == pytest.approx(0.75)
    assert share(focused, "language", "zh") == pytest.approx(0.125)

    balanced = compute_language_sample_weights(rows, corpus_power=1.0, balance_languages=True)
    for lang in ("ja", "zh", "en"):
        assert share(balanced, "language", lang) == pytest.approx(1 / 3)
    assert share(balanced, "corpus", "basis_zh") == pytest.approx(1 / 6)

    assert expected_label_counts(rows, focused, 80) == {
        "sad": 60, "happy": 3, "angry": 7, "neutral": 10,
    }
    with pytest.raises(ValueError, match="No training rows"):
        compute_language_sample_weights(rows, target_language="ko")


def test_ema_warmup_and_macro_recall() -> None:
    assert ema_decay_at(0, 0.99) == pytest.approx(0.1)
    assert ema_decay_at(10_000, 0.99) == 0.99
    assert macro_recall([0, 0, 0, 1], [0, 0, 0, 0]) == pytest.approx(0.5)


# --- configs ---------------------------------------------------------------------------------


def test_model2_configs_and_model1_isolation() -> None:
    lid = load_config(CONFIGS / "experiments/model2_lid.yaml")
    ser = load_config(CONFIGS / "experiments/model2_ser.yaml")
    control = load_config(CONFIGS / "experiments/model1_robust_v3.yaml")

    assert lid["training"]["monitor"] == "val_lang_uar"
    assert (lid["loss"]["emotion_loss_weight"], lid["loss"]["lang_loss_weight"]) == (0.0, 1.0)
    assert ser["loss"]["lang_loss_weight"] == 0.0
    assert ser["training"]["freeze_backbone_epochs"] == 0
    assert lid["augmentation"] == ser["augmentation"] == control["augmentation"]
    assert control["augmentation"]["mode"] == "compose"
    for cfg in (lid, ser, control):
        assert cfg["model"]["backbone"] == "facebook/wav2vec2-xls-r-300m"
        assert not set(cfg["training"]["val_conditions"]) - {
            "noise_0db", "noise_10db", "reverb", "telephony_8k",
        }

    # Null here means "required from the CLI", so only the expert config may list these keys.
    for cfg in (lid, control):
        assert not {"target_language", "init_checkpoint"} & set(cfg["training"])

    new_options = {
        "target_language", "other_language_ratio", "balance_languages", "val_conditions",
        "ema_decay", "init_checkpoint",
    }
    for name in ("model1_clean", "model1_robust"):
        cfg = load_config(CONFIGS / f"experiments/{name}.yaml")
        assert not new_options & set(cfg["training"])
        assert "mode" not in cfg["augmentation"] and "speed_perturb" not in cfg["augmentation"]


def test_train_cli_expert_overrides() -> None:
    proc = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts/train.py"),
            "--config", str(CONFIGS / "experiments/model2_ser.yaml"),
            "--target-language", "ja", "--init-checkpoint", "repo/x:best.pt", "--dry-run",
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cfg = json.loads(proc.stdout)
    assert cfg["experiment"]["name"] == "model2_ser_ja"
    assert cfg["training"]["target_language"] == "ja"
    assert cfg["training"]["init_checkpoint"] == "repo/x:best.pt"


@pytest.mark.parametrize(
    ("args", "missing"),
    [(["--init-checkpoint", "x.pt"], "--target-language"),
     (["--target-language", "ja"], "--init-checkpoint")],
)
def test_train_cli_refuses_incomplete_expert_run(args: list[str], missing: str) -> None:
    proc = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts/train.py"),
            "--config", str(CONFIGS / "experiments/model2_ser.yaml"), *args,
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 1
    assert missing in proc.stderr and "Traceback" not in proc.stderr


# --- routing ---------------------------------------------------------------------------------


def test_route_modes_and_missing_experts() -> None:
    lang = np.array([[0.6, 0.4], [0.995, 0.005]])
    experts = np.array(
        [[[0.55, 0.45], [0.0, 1.0]], [[0.2, 0.8], [np.nan, np.nan]]]
    )
    np.testing.assert_allclose(route(lang, experts, "hard"), [[0.55, 0.45], [0.2, 0.8]])
    # Row 0: the runner-up language overturns the decision. Row 1: the skipped expert is ignored.
    np.testing.assert_allclose(route(lang, experts, "soft"), [[0.33, 0.67], [0.2, 0.8]])
    np.testing.assert_allclose(
        route(lang, experts, "oracle", np.array([1, 0])), [[0.0, 1.0], [0.2, 0.8]]
    )
    with pytest.raises(ValueError, match="not computed"):
        route(lang, experts, "oracle", np.array([1, 1]))
    with pytest.raises(ValueError, match="Unknown routing"):
        route(lang, experts, "average")


def _scores(multi_better: bool) -> PipelineScores:
    """Perfect experts and language ID, except that the center crop may get emotions wrong."""
    n = 40
    lang_idx, emo_idx = np.arange(n) % 5, np.arange(n) // 5 % 4
    language_probs = np.eye(5)[lang_idx]
    right = np.repeat(np.eye(4)[emo_idx][:, None, :], 5, axis=1)
    wrong = np.repeat(np.eye(4)[(emo_idx + 1) % 4][:, None, :], 5, axis=1)
    return PipelineScores(
        utterance_ids=[f"u{i}" for i in range(n)],
        conditions=["clean" if i < n // 2 else "noise_0db" for i in range(n)],
        languages=[LANGS[i] for i in lang_idx],
        emotions=[EMOTIONS[i] for i in emo_idx],
        language_labels=LANGS,
        emotion_labels=EMOTIONS,
        language_probs={"center": language_probs, "multi": language_probs},
        expert_probs={"center": wrong if multi_better else right, "multi": right},
    )


def test_selection_uses_validation_only_and_prefers_the_simplest(tmp_path: Path) -> None:
    assert select_on_validation(_scores(multi_better=False))[0] == ("center", "hard")
    assert select_on_validation(_scores(multi_better=True))[0] == ("multi", "hard")

    # Validation ties, so the center crop is kept even though "multi" is better on test.
    report = write_pipeline_report(_scores(False), _scores(True), tmp_path)
    selected = [r for r in report["routing_comparison"] if r["selected"]]
    assert [(r["windows"], r["routing"], r["emotion_uar"]) for r in selected] == [
        ("center", "hard", 0.0)
    ]


def test_pipeline_cli_rebuilds_reports_offline(tmp_path: Path) -> None:
    scores = _scores(multi_better=True)
    scores.save(tmp_path / "val_scores.npz")
    scores.save(tmp_path / "test_scores.npz")
    assert predict(PipelineScores.load(tmp_path / "test_scores.npz"), "multi", "hard") == predict(
        scores, "multi", "hard"
    )
    script = [
        sys.executable, str(REPO_ROOT / "scripts/evaluate_pipeline.py"),
        "--config", str(CONFIGS / "experiments/model2_ser.yaml"),
        "--output-dir", str(tmp_path / "out"),
    ]
    ok = subprocess.run(
        [*script, "--scores-dir", str(tmp_path)], capture_output=True, text=True, check=False
    )
    assert ok.returncode == 0, ok.stderr
    assert "Routing Comparison" in (tmp_path / "out/eval_report.md").read_text(encoding="utf-8")
    assert (tmp_path / "out/predictions.csv").is_file()

    for extra in ([], ["--models-dir", str(tmp_path / "missing")]):
        bad = subprocess.run([*script, *extra], capture_output=True, text=True, check=False)
        assert bad.returncode == 1
        assert "Error:" in bad.stderr and "Traceback" not in bad.stderr

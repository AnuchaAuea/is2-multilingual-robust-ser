from __future__ import annotations

import os
import random
import sys
import types
from typing import Any

import pytest

from ser.utils.seed import set_seed
from ser.utils.tracking import ExperimentTracker, create_tracker


def test_set_seed_reproducible_python_random() -> None:
    returned = set_seed(123)
    seq_a = [random.random() for _ in range(5)]

    set_seed(123)
    seq_b = [random.random() for _ in range(5)]

    assert returned == 123
    assert os.environ["PYTHONHASHSEED"] == "123"
    assert seq_a == seq_b


def test_noop_tracker_lifecycle() -> None:
    tracker = create_tracker({"backend": "none"}, run_name="smoke")
    assert isinstance(tracker, ExperimentTracker)

    with tracker:
        tracker.start({"lr": 1e-4})
        tracker.log_metrics({"uar": 0.72, "macro_f1": 0.70}, step=1)
        tracker.alert("spike", "loss=9.9", level="WARN")

    assert tracker.history == [{"step": 1, "metrics": {"uar": 0.72, "macro_f1": 0.70}}]
    assert tracker.alerts == [{"title": "spike", "text": "loss=9.9", "level": "WARN"}]


def test_trackio_tracker_defaults_private_true(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {"logs": [], "alerts": [], "finished": False}

    fake_trackio = types.ModuleType("trackio")

    class _AlertLevel:
        INFO = "INFO"
        WARN = "WARN"
        ERROR = "ERROR"

    def _init(**kwargs: Any) -> None:
        calls["init"] = kwargs

    def _log(metrics: dict[str, Any], step: int | None = None) -> None:
        calls["logs"].append((metrics, step))

    def _alert(*, title: str, text: str, level: Any) -> None:
        calls["alerts"].append({"title": title, "text": text, "level": level})

    def _finish() -> None:
        calls["finished"] = True

    fake_trackio.AlertLevel = _AlertLevel  # type: ignore[attr-defined]
    fake_trackio.init = _init  # type: ignore[attr-defined]
    fake_trackio.log = _log  # type: ignore[attr-defined]
    fake_trackio.alert = _alert  # type: ignore[attr-defined]
    fake_trackio.finish = _finish  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "trackio", fake_trackio)

    tracker = create_tracker(
        {"backend": "trackio", "project": "is2", "space_id": "me/is2-trackio"},
        run_name="run1",
    )
    with tracker:
        tracker.start({"lr": 1e-4})
        tracker.log_metrics({"uar": 0.78}, step=2)
        tracker.alert("nan", "loss is NaN", level="ERROR")

    assert calls["init"]["project"] == "is2"
    assert calls["init"]["name"] == "run1"
    assert calls["init"]["space_id"] == "me/is2-trackio"
    assert calls["init"]["private"] is True
    assert calls["init"]["config"] == {"lr": 1e-4}
    assert calls["logs"] == [({"uar": 0.78}, 2)]
    assert calls["alerts"] == [{"title": "nan", "text": "loss is NaN", "level": "ERROR"}]
    assert calls["finished"] is True


def test_trackio_tracker_ignores_unexpanded_space_id(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}
    fake_trackio = types.ModuleType("trackio")
    fake_trackio.init = lambda **kwargs: calls.update(kwargs)  # type: ignore[attr-defined]
    fake_trackio.log = lambda metrics, step=None: None  # type: ignore[attr-defined]
    fake_trackio.finish = lambda: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "trackio", fake_trackio)

    tracker = create_tracker(
        {"backend": "trackio", "project": "is2", "space_id": "${SER_TRACKIO_SPACE_ID}"},
    )
    tracker.start({"seed": 42})
    tracker.finish()

    assert calls["space_id"] is None
    assert calls["private"] is True


def test_trackio_tracker_private_none_defaults_true(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}
    fake_trackio = types.ModuleType("trackio")
    fake_trackio.init = lambda **kwargs: calls.update(kwargs)  # type: ignore[attr-defined]
    fake_trackio.finish = lambda: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "trackio", fake_trackio)

    tracker = create_tracker(
        {"backend": "trackio", "project": "is2", "space_id": "me/s", "private": None},
    )
    tracker.start({"seed": 42})
    tracker.finish()

    assert calls["private"] is True


def test_trackio_tracker_ignores_partial_unexpanded_space_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, Any] = {}
    fake_trackio = types.ModuleType("trackio")
    fake_trackio.init = lambda **kwargs: calls.update(kwargs)  # type: ignore[attr-defined]
    fake_trackio.finish = lambda: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "trackio", fake_trackio)

    tracker = create_tracker(
        {"backend": "trackio", "project": "is2", "space_id": "${HF_NAMESPACE}/is2-trackio"},
    )
    tracker.start({"seed": 42})
    tracker.finish()

    assert calls["space_id"] is None


def test_trackio_tracker_missing_dependency_raises_helpful_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "trackio", None)

    tracker = create_tracker({"backend": "trackio", "project": "is2"})
    with pytest.raises(ImportError, match=r'pip install -e "\.\[hf\]"'):
        tracker.start({"seed": 42})


def test_create_tracker_unknown_backend_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported tracking backend"):
        create_tracker({"backend": "invalid"})

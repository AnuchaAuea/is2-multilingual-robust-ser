"""Experiment tracking adapter supporting Trackio (HF Spaces) and offline no-op mode."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from types import TracebackType
from typing import Any

_UNEXPANDED_ENV_PATTERN = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")


class ExperimentTracker(ABC):
    """Unified interface for experiment metric & alert logging."""

    def __enter__(self) -> ExperimentTracker:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.finish()

    @abstractmethod
    def start(self, config: dict[str, Any]) -> None:
        """Initialize the tracking run with resolved configuration."""

    @abstractmethod
    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log scalar metrics for an optional training/evaluation step."""

    @abstractmethod
    def alert(self, title: str, text: str, level: str = "WARN") -> None:
        """Emit a diagnostic alert (INFO, WARN, or ERROR)."""

    @abstractmethod
    def finish(self) -> None:
        """Finalize the run and flush buffered metrics."""


class NoOpTracker(ExperimentTracker):
    """Offline in-memory tracker used for local smoke tests and unit tests."""

    def __init__(self, run_name: str | None = None) -> None:
        self.run_name = run_name
        self.config: dict[str, Any] | None = None
        self.history: list[dict[str, Any]] = []
        self.alerts: list[dict[str, str]] = []
        self.finished = False

    def start(self, config: dict[str, Any]) -> None:
        self.config = dict(config)
        self.finished = False

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        self.history.append({"step": step, "metrics": dict(metrics)})

    def alert(self, title: str, text: str, level: str = "WARN") -> None:
        self.alerts.append({"title": title, "text": text, "level": level.upper()})

    def finish(self) -> None:
        self.finished = True


class TrackioTracker(ExperimentTracker):
    """Trackio backend syncing runs to a private Hugging Face Space by default."""

    def __init__(self, tracking_cfg: dict[str, Any], run_name: str | None = None) -> None:
        self._cfg = dict(tracking_cfg)
        self._run_name = run_name
        self._trackio: Any = None
        self._started = False

    @staticmethod
    def _normalize_space_id(raw_space_id: Any) -> str | None:
        if not isinstance(raw_space_id, str):
            return None
        cleaned = raw_space_id.strip()
        if not cleaned or _UNEXPANDED_ENV_PATTERN.search(cleaned):
            return None
        return cleaned

    def start(self, config: dict[str, Any]) -> None:
        try:
            import trackio  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                'Trackio is not installed. Install Hugging Face tracking extras with: '
                'pip install -e ".[hf]"'
            ) from exc

        self._trackio = trackio
        project = str(self._cfg.get("project", "is2-multilingual-ser"))
        space_id = self._normalize_space_id(self._cfg.get("space_id"))
        raw_private = self._cfg.get("private")
        private = True if raw_private is None else bool(raw_private)

        init_kwargs: dict[str, Any] = {
            "project": project,
            "config": config,
            "space_id": space_id,
            "private": private,
        }
        if self._run_name is not None:
            init_kwargs["name"] = self._run_name

        trackio.init(**init_kwargs)
        self._started = True

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        if not self._started or self._trackio is None:
            raise RuntimeError("Tracker must be started via start() before logging metrics.")
        if step is None:
            self._trackio.log(metrics)
        else:
            self._trackio.log(metrics, step=step)

    def alert(self, title: str, text: str, level: str = "WARN") -> None:
        if not self._started or self._trackio is None:
            raise RuntimeError("Tracker must be started via start() before firing alerts.")
        level_key = level.upper()
        alert_levels = getattr(self._trackio, "AlertLevel", None)
        if alert_levels is None or not hasattr(alert_levels, level_key):
            raise ValueError(f"Unsupported Trackio alert level: {level!r}")
        self._trackio.alert(title=title, text=text, level=getattr(alert_levels, level_key))

    def finish(self) -> None:
        if self._started and self._trackio is not None:
            self._trackio.finish()
            self._started = False


def create_tracker(
    tracking_cfg: dict[str, Any] | None,
    run_name: str | None = None,
) -> ExperimentTracker:
    """Create an ExperimentTracker from the ``tracking`` config section."""
    cfg = tracking_cfg or {}
    backend = str(cfg.get("backend") or "none").lower()
    if backend == "none":
        return NoOpTracker(run_name=run_name)
    if backend == "trackio":
        return TrackioTracker(tracking_cfg=cfg, run_name=run_name)
    raise ValueError(
        f"Unsupported tracking backend {backend!r}. Expected one of: 'trackio', 'none'."
    )

"""Metadata-only dataset row fetcher for Hugging Face Dataset Viewer and local JSONL."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

HF_VIEWER_BASE_URL = "https://datasets-server.huggingface.co"
_AUDIO_SKIP_KEYS = {"audio", "speech", "wav", "mp3"}


def resolve_hf_token(env_file: str | Path | None = None) -> str | None:
    """Resolve HF_TOKEN from environment, ``.env``, or local HF token cache (never prints it)."""
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = (os.environ.get(env_key) or "").strip()
        if val:
            return val

    candidate_files: list[Path] = []
    if env_file is not None:
        candidate_files.append(Path(env_file))
    candidate_files.extend(
        [
            Path.cwd() / ".env",
            Path(__file__).resolve().parents[3] / ".env",
            Path.home() / ".cache/huggingface/token",
            Path.home() / ".huggingface/token",
        ]
    )

    for path in candidate_files:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if path.name == ".env":
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith(("HF_TOKEN=", "HUGGING_FACE_HUB_TOKEN=")):
                    val = stripped.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
        else:
            first = text.strip().splitlines()
            if first and first[0].strip():
                return first[0].strip()
    return None


class _ScanLimitError(RuntimeError):
    """Raised when HF Dataset Viewer rejects a window with HTTP 422 (scan limit exceeded)."""


def _retry_after_seconds(exc: urllib.error.HTTPError, attempt: int) -> float:
    header_val = exc.headers.get("Retry-After") if exc.headers else None
    if header_val:
        try:
            return max(1.0, min(120.0, float(header_val)))
        except ValueError:
            pass
    if exc.code == 429:
        return min(90.0, 5.0 * (2**attempt))
    return 1.5 * (attempt + 1)


def _http_get_json(url: str, token: str | None = None, retries: int = 6) -> dict[str, Any]:
    headers = {"User-Agent": "is2-multilingual-ser/0.1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code == 422:
                raise _ScanLimitError(f"HTTP 422 scan limit exceeded for {url}") from exc
            if exc.code in (401, 403, 404):
                raise RuntimeError(
                    f"HTTP {exc.code} while requesting {url}. "
                    "Verify dataset access and HF_TOKEN in .env."
                ) from exc
            time.sleep(_retry_after_seconds(exc, attempt))
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts: {last_exc}") from last_exc


def _is_audio_column_value(value: Any) -> bool:
    if isinstance(value, list) and value and isinstance(value[0], dict):
        first = value[0]
        return "src" in first and str(first.get("type", "")).startswith("audio/")
    if isinstance(value, dict):
        return "src" in value and str(value.get("type", "")).startswith("audio/")
    return False


def _strip_audio_fields(row: dict[str, Any], row_idx: int) -> dict[str, Any]:
    cleaned = {
        k: v
        for k, v in row.items()
        if k not in _AUDIO_SKIP_KEYS and not _is_audio_column_value(v)
    }
    cleaned["_hf_row_idx"] = row_idx
    return cleaned


def _build_cache_path(cache_dir: Path, corpus_cfg: dict[str, Any]) -> Path:
    name = re.sub(r"[^a-zA-Z0-9_-]", "_", str(corpus_cfg.get("name", "corpus")))
    cfg = re.sub(r"[^a-zA-Z0-9_-]", "_", str(corpus_cfg.get("hf_config", "default")))
    spl = re.sub(r"[^a-zA-Z0-9_-]", "_", str(corpus_cfg.get("hf_split", "train")))
    block_cfg = corpus_cfg.get("block_sampling")
    if isinstance(block_cfg, dict):
        nb = int(block_cfg.get("num_blocks", 0))
        sub_n = len(block_cfg.get("sub_block_offsets", [0]))
        rps = int(block_cfg.get("rows_per_sub_block", 0))
        return cache_dir / f"{name}__{cfg}__{spl}__blk{nb}x{sub_n}x{rps}.jsonl"
    return cache_dir / f"{name}__{cfg}__{spl}.jsonl"


def _fetch_hf_rows_window(
    dataset: str,
    config: str,
    split: str,
    offset: int,
    length: int,
    token: str | None,
) -> tuple[list[dict[str, Any]], int]:
    cur_len = max(1, length)
    while True:
        url = f"{HF_VIEWER_BASE_URL}/rows?" + urllib.parse.urlencode(
            {
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": offset,
                "length": cur_len,
            }
        )
        try:
            payload = _http_get_json(url, token=token)
            break
        except _ScanLimitError:
            if cur_len <= 1:
                raise
            cur_len = max(1, cur_len // 2)

    rows = [
        _strip_audio_fields(item.get("row", {}), int(item.get("row_idx", offset + i)))
        for i, item in enumerate(payload.get("rows", []))
    ]
    total = int(payload.get("num_rows_total", offset + len(rows)))
    return rows, total


def _fetch_hf_viewer(
    corpus_cfg: dict[str, Any],
    token: str | None,
    part_path: Path | None = None,
) -> list[dict[str, Any]]:
    dataset = str(corpus_cfg["hf_dataset"])
    config = str(corpus_cfg.get("hf_config", "default"))
    split = str(corpus_cfg.get("hf_split", "train"))
    page_size = min(100, int(corpus_cfg.get("page_size", 50)))
    request_delay = float(corpus_cfg.get("request_delay_sec", 0.35))
    max_rows = corpus_cfg.get("max_rows")

    all_rows: list[dict[str, Any]] = []
    block_cfg = corpus_cfg.get("block_sampling")

    if isinstance(block_cfg, dict):
        start_offset = int(block_cfg.get("start_offset", 0))
        num_blocks = int(block_cfg["num_blocks"])
        block_stride = int(block_cfg["block_stride"])
        sub_offsets = [int(x) for x in block_cfg.get("sub_block_offsets", [0])]
        rows_per_sub = int(block_cfg["rows_per_sub_block"])

        for blk in range(num_blocks):
            base = start_offset + blk * block_stride
            for sub in sub_offsets:
                fetched = 0
                while fetched < rows_per_sub:
                    chunk = min(page_size, rows_per_sub - fetched)
                    batch, _ = _fetch_hf_rows_window(
                        dataset=dataset,
                        config=config,
                        split=split,
                        offset=base + sub + fetched,
                        length=chunk,
                        token=token,
                    )
                    if not batch:
                        break
                    all_rows.extend(batch)
                    fetched += len(batch)
                    if request_delay > 0:
                        time.sleep(request_delay)
        return all_rows

    # Resume incremental pagination if a .part file already exists.
    offset = int(corpus_cfg.get("start_offset", 0))
    if part_path is not None and part_path.is_file():
        with part_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    all_rows.append(json.loads(line))
        offset += len(all_rows)

    total_rows: int | None = None
    while True:
        chunk = page_size
        if max_rows is not None:
            remaining = int(max_rows) - len(all_rows)
            if remaining <= 0:
                break
            chunk = min(chunk, remaining)

        batch, reported_total = _fetch_hf_rows_window(
            dataset=dataset,
            config=config,
            split=split,
            offset=offset,
            length=chunk,
            token=token,
        )
        if total_rows is None:
            total_rows = reported_total
        if not batch:
            break

        all_rows.extend(batch)
        if part_path is not None:
            part_path.parent.mkdir(parents=True, exist_ok=True)
            with part_path.open("a", encoding="utf-8") as fh:
                for row in batch:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        offset += len(batch)
        if offset >= total_rows:
            break
        if request_delay > 0:
            time.sleep(request_delay)

    return all_rows


def _fetch_local_jsonl(corpus_cfg: dict[str, Any], base_dir: Path | None) -> list[dict[str, Any]]:
    raw_path = Path(str(corpus_cfg["local_path"]))
    if not raw_path.is_absolute() and base_dir is not None:
        raw_path = base_dir / raw_path
    if not raw_path.is_file():
        raise FileNotFoundError(f"Local JSONL metadata file not found: {raw_path}")

    rows: list[dict[str, Any]] = []
    with raw_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            item.setdefault("_hf_row_idx", idx)
            rows.append(item)
    return rows


def fetch_corpus_rows(
    corpus_cfg: dict[str, Any],
    cache_dir: str | Path,
    refresh_cache: bool = False,
    token: str | None = None,
    base_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Fetch metadata rows for one corpus config.

    Returns ``(rows, from_cache)``.
    """
    source_type = str(corpus_cfg.get("source_type", "hf_viewer")).strip().lower()
    if source_type == "local_jsonl":
        return _fetch_local_jsonl(corpus_cfg, base_dir=base_dir), False

    if source_type != "hf_viewer":
        raise ValueError(f"Unsupported corpus source_type: {source_type!r}")

    cache_path = _build_cache_path(Path(cache_dir), corpus_cfg)
    part_path = cache_path.with_suffix(".jsonl.part")
    if refresh_cache and part_path.is_file():
        part_path.unlink()

    if cache_path.is_file() and not refresh_cache:
        cached_rows: list[dict[str, Any]] = []
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    cached_rows.append(json.loads(line))
        return cached_rows, True

    rows = _fetch_hf_viewer(corpus_cfg, token=token, part_path=part_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if part_path.is_file():
        part_path.replace(cache_path)
    else:
        with cache_path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows, False

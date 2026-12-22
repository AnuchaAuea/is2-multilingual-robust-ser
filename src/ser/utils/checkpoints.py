"""Checkpoint location helpers shared by training and evaluation."""

from __future__ import annotations

from pathlib import Path

from ser.data.hf_fetcher import resolve_hf_token


def resolve_checkpoint_path(checkpoint: str) -> Path:
    """Return a local file for a path or a ``repo_id:path/in/repo`` Hub spec."""
    local = Path(checkpoint)
    if local.is_file():
        return local

    # Support HF Hub format: "namespace/repo:path/in/repo/best.pt"
    if ":" in checkpoint and not checkpoint.startswith("/"):
        repo_id, filename = checkpoint.split(":", 1)
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ImportError(
                'Downloading checkpoints from HF Hub requires `huggingface-hub`. '
                'Install with: pip install -e ".[hf]"'
            ) from exc
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="model",
            token=resolve_hf_token(),
        )
        return Path(downloaded)

    raise FileNotFoundError(f"Checkpoint file not found: {checkpoint}")

"""Dataset manifests, cross-corpus label harmonization, and speaker-disjoint splits."""

from ser.data.dataset import (
    AudioBatchCollator,
    ManifestAudioDataset,
    WindowedDataset,
    collate_windows,
    expand_validation_rows,
    read_eval_manifest_rows,
    seed_dataloader_worker,
)
from ser.data.harmonize import cap_neutral_records, harmonize_corpus_rows, harmonize_row
from ser.data.hf_fetcher import fetch_corpus_rows, resolve_hf_token
from ser.data.schema import (
    MANIFEST_COLUMNS,
    UtteranceRecord,
    read_manifest_csv,
    write_manifest_csv,
)
from ser.data.splits import (
    DEFAULT_SPLIT_RATIOS,
    assign_speaker_disjoint_splits,
    build_summary,
    validate_speaker_disjoint,
)

__all__ = [
    "AudioBatchCollator",
    "DEFAULT_SPLIT_RATIOS",
    "MANIFEST_COLUMNS",
    "ManifestAudioDataset",
    "UtteranceRecord",
    "WindowedDataset",
    "assign_speaker_disjoint_splits",
    "build_summary",
    "cap_neutral_records",
    "collate_windows",
    "expand_validation_rows",
    "fetch_corpus_rows",
    "harmonize_corpus_rows",
    "harmonize_row",
    "read_eval_manifest_rows",
    "read_manifest_csv",
    "resolve_hf_token",
    "seed_dataloader_worker",
    "validate_speaker_disjoint",
    "write_manifest_csv",
]

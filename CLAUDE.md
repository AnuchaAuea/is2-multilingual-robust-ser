# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Master's independent study (IS2): multilingual speech emotion recognition (th, zh, ja, ko, en; neutral, happy, sad, angry) robust to noise, reverb and telephony. README, session logs, thesis docs and the Kaggle notebook are written in Thai.

Current status, latest results and next steps live in `session-logs/RESEARCH_STATE.md`. Read it before research work.

## Commands

```bash
python3.13 -m venv .venv   # first time only
make setup-dev   # install ".[dev]" into .venv
make test        # pytest
make lint        # ruff check src scripts tests
```

```bash
# Single test
.venv/bin/pytest tests/test_evaluation.py::test_evaluate_cli_offline_predictions_csv_and_dry_run -v

# Resolve and print a merged config without running anything (every script has --dry-run)
.venv/bin/python scripts/train.py --config configs/experiments/model1_clean.yaml --dry-run

# Re-score existing predictions on the Mac (no torch needed)
.venv/bin/python scripts/evaluate.py --config configs/experiments/model1_clean.yaml \
  --predictions-csv <predictions.csv> --output-dir <dir>
```

Run everything from the repo root: manifest, asset and output paths are CWD-relative. `ruff format` is not enforced and would rewrite existing files, so don't reformat wholesale.

## Searching: use graphify first

When looking for anything in this repo (a definition, callers, tests, how a feature spans files, a notes section), query the graph in `graphify-out/` before `grep` or opening files:

```bash
graphify def NAME            # also: callers NAME, callees NAME, tests NAME, importers FILE, outline FILE
graphify query "<question>"  # broad questions; explain "<concept>" and path "<A>" "<B>" for relationships
graphify section "<heading>" # text of one Markdown section
```

- Run `graphify update .` after changing code (local, no API cost), and first if `graphify-out/graph.json` is missing: the folder is gitignored.
- Fall back to `grep` when graphify finds nothing, for exact strings, config keys and data files, or when a complete caller list matters. Without ripgrep installed, `callers` can under-report.

## Two machines

- **Local Mac (M4):** the `.venv` has no torch. `torch`, `transformers`, `datasets`, `huggingface_hub` and `trackio` must stay lazily imported inside functions, raising an `ImportError` with an install hint, so scripts exit cleanly without a traceback (test-enforced).
- **Kaggle T4:** real training runs through `notebooks/kaggle_train_model1.ipynb` and `kaggle_train_model2.ipynb`, which clone/pull from GitHub. Unpushed changes never reach it. It installs the package with `--no-deps`, so a new dependency also has to be added to its `pip install` line. GPU smoke test: `scripts/train.py --config configs/experiments/model1_clean.yaml --max-samples 16`.

## Pipeline

Reusable logic belongs in `src/ser`, not notebooks. The scripts are CLIs over it, except `prepare_noise_rir.py`, which holds its own selection and split logic and takes `--output-dir` rather than `--config`.

1. `prepare_manifests.py --config configs/data/multilingual_5lang.yaml`: fetches **metadata only** from the HF Dataset Viewer, maps each corpus to the 4 labels, caps neutral, makes speaker-disjoint splits, writes `data/manifests/multilingual_5lang/{all,train,val,test}.csv` and `summary.json`.
2. `build_corrupted_eval.py --config ...`: expands `test.csv` into `eval_conditions.csv` (each clip × each of `eval_conditions`), storing only the condition name and a deterministic seed.
3. `prepare_noise_rir.py`: downloads ESC-50 noise and MIT RIRs into disjoint `train/` and `eval/` folders.
4. `train.py --config ...`: `MultiTaskTrainer` writes `best.pt` and `train_history.json`.
5. `evaluate.py --config ... --checkpoint <path | repo_id:path>`: writes `predictions.csv` and `eval_report.{json,md}`.

Audio is loaded lazily at training time: manifest rows carry `(hf_dataset, hf_config, hf_split, hf_row_idx)` coordinates, and `ManifestAudioDataset` (`src/ser/data/dataset.py`) does resample → RMS normalise → crop → augment (train) or apply the row's condition (eval) → zero-mean/unit-variance. Degraded audio is generated on the fly here.

The model (`src/ser/models/proposed/multitask_ser.py`) is one wav2vec2 backbone with learned layer weighting and attentive statistics pooling, feeding separate emotion and language heads. Training freezes the backbone for the first epochs, gives it its own warmup afterwards, selects on val emotion UAR, and fits a logit-prior `tau` on val. The checkpoint stores model config, label order and that calibration; evaluation uses them over the YAML, while audio and augmentation settings still come from the YAML.

### Model 2 (language ID, then a per-language emotion expert)

Same model class and trainer as Model 1; everything new is an option that is off by default, so `model1_clean.yaml` and `model1_robust.yaml` still reproduce earlier runs.

- `model1_robust_v3.yaml` trains Model 1 with the Model 2 recipe. It is both the matched control and the warm start for the experts. `model2_lid.yaml` trains language ID. `model2_ser.yaml` trains one expert: `scripts/train.py --config ... --target-language ja --init-checkpoint <best.pt>`.
- `scripts/evaluate_pipeline.py --models-dir <dir or repo_id:folder>` expects `model2_lid/best.pt` and `model2_ser_<lang>/best.pt`, and saves raw probabilities as `.npz`. `--scores-dir` rebuilds the reports from those on the Mac.
- `notebooks/kaggle_train_model2.ipynb` runs all stages and skips finished ones. Its `BRANCH` variable selects the Git branch.

## Config system

`load_config` merges the files listed under `defaults:` (paths relative to the declaring file) in order, then applies the file's own keys. Dicts merge; lists are replaced. `${VAR}` expands from the process environment only. `.env` is read solely for `HF_TOKEN`, so `SER_TRACKIO_SPACE_ID` must be exported to take effect. `hub.namespace` and `hub.dataset_repo` are not read.

## Experimental invariants

Model comparisons depend on these:

- No speaker appears in more than one split.
- Class weights come from `train.csv` only; the calibration `tau` is tuned on val only.
- Train and eval noise/RIR files never overlap. Degraded validation audio uses the **train** files (`condition_assets="train"`).
- Window mode, routing and other choices are made on val. Compare Model 2 with `model1_robust_v3` scored with the same `--max-windows`, not with v2 numbers alone.
- `model1_clean.yaml` and `model1_robust.yaml` keep identical `loss` and `training` blocks (test-enforced); they differ in augmentation.

## Traps

- **Only `model1_*.yaml` and `model2_*.yaml` are real experiments.** `baseline.yaml` and `proposed.yaml` (which the README quickstart points to) use the empty `multilingual_template`, and the trainer ignores their `training.lr` (it reads `lr_backbone`/`lr_head`). `model.family` is not read and `models/baselines/` is empty: every config builds the same multitask model. `debug_local.yaml` is useful only with `--dry-run`.
- **Missing noise/RIR assets silently become synthetic noise and reverb**, giving numbers that are not comparable with real-asset runs. Check the "N real noise WAVs" line in the logs. The `synthetic_fallback` config key is not read.
- **Stale caches.** The metadata cache filename (`data/manifests/.cache/`) does not encode `start_offset`, `block_stride`, sub-block offset values or `max_rows`, so pass `--refresh-cache` after changing them. Rebuilding manifests does not refresh `eval_conditions.csv`. The notebook's `_is_v2_manifest` check can also reuse old manifests on Kaggle after data rules change.
- `build_corrupted_eval.py --render-wav-dir` points rows at already-degraded WAVs but keeps their `condition`, so the dataset would corrupt them a second time.
- `hub.model_repo` is empty, so the trainer's Hub upload does nothing; the notebook's last cell uploads checkpoints.
- `data/README.md` lists an older manifest schema; `MANIFEST_COLUMNS` in `src/ser/data/schema.py` is authoritative.

## Records

- `session-logs/RESEARCH_STATE.md` is a living summary (≤ 80 lines, edited in place); per-day topic notes sit in `session-logs/YYYY-MM-DD/`. The hook in `.agents/` belongs to Antigravity, not Claude Code.
- Checkpoints and data are gitignored; model reports and predictions under `experiments/proposed/**/model*/` are tracked. Thesis-bound tables and figures go to `thesis/tables/` and `thesis/figures/`, captioned with the run name or HF revision.

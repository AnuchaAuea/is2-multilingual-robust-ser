# Graph Report - IS2  (2026-12-22)

## Corpus Check
- Corpus is ~27,580 words - fits in a single context window. You may not need a graph.

## Summary
- 824 nodes · 1480 edges · 24 communities (21 shown, 3 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 33 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Audio Preprocessing and Augmentation
- Multitask SER Model and Training
- Data Loading and Harmonization
- YAML Config and Test Suite
- Reproducibility and Experiment Tracking
- 5-Language Corpus Sampling Config
- Pipeline CLI Scripts
- Model 1 Clean Experiment Config
- Model 1 Robust Experiment Config
- Session Hook and HF Fetcher
- 5-Language Emotion Label Mapping
- Research Session Logs and Milestones
- Balanced Evaluation and Reporting
- Acoustic Channel Augmentation Config
- Clean-Only Augmentation Config
- Base Project Configuration
- Project Architecture and Documentation
- Local Debug Experiment Config
- Baseline Experiment Config
- Proposed Experiment Config
- Multilingual Data Template Config
- Project Metadata

## God Nodes (most connected - your core abstractions)
1. `to_mono()` - 22 edges
2. `label_map` - 21 edges
3. `corpora` - 20 edges
4. `_basis_defaults` - 17 edges
5. `training` - 16 edges
6. `training` - 16 edges
7. `UtteranceRecord` - 16 edges
8. `build_multitask_ser_model()` - 16 edges
9. `create_tracker()` - 16 edges
10. `_make_sine()` - 16 edges

## Surprising Connections (you probably didn't know these)
- `Five-Stage SER Data and Training Pipeline` --semantically_similar_to--> `No Core Training Loop in Notebooks Rule`  [INFERRED] [semantically similar]
  CLAUDE.md → notebooks/README.md
- `test_select_audio_from_hf_row_supports_v2_dict_v4_decoder_and_bytes()` --calls--> `_select_audio_from_hf_row()`  [INFERRED]
  tests/test_audio_pipeline.py → src/ser/data/dataset.py
- `test_deep_merge_preserves_nested_siblings()` --calls--> `deep_merge()`  [EXTRACTED]
  tests/test_config.py → src/ser/utils/config.py
- `test_load_experiment_configs()` --calls--> `load_config()`  [EXTRACTED]
  tests/test_config.py → src/ser/utils/config.py
- `test_noop_tracker_lifecycle()` --uses--> `ExperimentTracker`  [INFERRED]
  tests/test_utils.py → src/ser/utils/tracking.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Controlled Multilingual SER Training and Evaluation Pipeline** — claude_ser_pipeline, claude_lazy_audio_loading, claude_multitask_ser_model, claude_config_merging_system, claude_experimental_invariants [EXTRACTED 1.00]
- **IS2 Repository Documentation Modules** — readme_project_structure, data_readme_directory_layout, experiments_readme_layout, notebooks_readme_exploration_scope, thesis_readme_doc_structure [EXTRACTED 1.00]
- **Experiment-to-Thesis Provenance Flow** — claude_research_records, experiments_readme_naming_convention, experiments_readme_trackio_retrieval, notebooks_readme_exploration_scope, thesis_readme_results_sync [INFERRED 0.85]
- **IS2 Three-Model Multilingual SER Comparative Framework** — session_logs_2026_12_19_01_research_design_and_hook_model1_unified_multitask, session_logs_2026_12_19_01_research_design_and_hook_model2_twostage_pipeline, session_logs_2026_12_19_01_research_design_and_hook_model3_related_languages [EXTRACTED 1.00]
- **Model 1 Four-Stage End-to-End SER Pipeline** — session_logs_2026_12_19_02_dataset_curation_5lang_manifest_v1_5lang, session_logs_2026_12_19_03_preprocessing_augmentation_imbalance_audio_preprocessing_pipeline, session_logs_2026_12_20_01_model1_training_eval_code_multitask_ser_architecture_v1, session_logs_2026_12_20_01_model1_training_eval_code_evaluation_suite [INFERRED 0.95]
- **Model 1 v1-to-v2 Eight-Point Remediation Upgrade** — session_logs_2026_12_22_01_model1_v2_fixes_and_results_zero_mean_unit_var_norm, session_logs_2026_12_22_01_model1_v2_fixes_and_results_staged_lr_and_worker_rng, session_logs_2026_12_22_01_model1_v2_fixes_and_results_real_disjoint_noise_rir, session_logs_2026_12_22_01_model1_v2_fixes_and_results_corpus_shortcut_and_lang_smoothing, session_logs_2026_12_22_01_model1_v2_fixes_and_results_manifest_v2_5lang, session_logs_2026_12_22_01_model1_v2_fixes_and_results_asp_specaugment_logit_calibration [EXTRACTED 1.00]

## Communities (24 total, 3 thin omitted)

### Community 0 - "Audio Preprocessing and Augmentation"
Cohesion: 0.07
Nodes (35): add_noise_snr(), apply_channel_eq(), apply_condition(), apply_reverb(), apply_telephony(), derive_condition_seed(), _discover_wav_files(), _fft_bandpass() (+27 more)

### Community 1 - "Multitask SER Model and Training"
Cohesion: 0.05
Nodes (19): build_multitask_ser_model(), forward(), __init__(), _masked_stats_pool(), MultiTaskSERConfig, build_multitask_loss(), _compute_emotion_loss(), forward() (+11 more)

### Community 2 - "Data Loading and Harmonization"
Cohesion: 0.06
Nodes (18): AudioBatchCollator, _decode_audio_bytes(), _extract_waveform_and_sr(), ManifestAudioDataset, read_eval_manifest_rows(), seed_dataloader_worker(), _select_audio_from_hf_row(), cap_neutral_records() (+10 more)

### Community 3 - "YAML Config and Test Suite"
Cohesion: 0.06
Nodes (30): deep_merge(), _expand_env_vars(), load_config(), _load_recursive(), test_all_scripts_help_succeeds(), test_domain_subpackages_importable(), test_train_dry_run_resolves_debug_config(), test_train_empty_sections_and_invalid_yaml_handled_cleanly() (+22 more)

### Community 4 - "Reproducibility and Experiment Tracking"
Cohesion: 0.06
Nodes (13): set_seed(), create_tracker(), ExperimentTracker, NoOpTracker, TrackioTracker, test_create_tracker_unknown_backend_raises(), test_noop_tracker_lifecycle(), test_set_seed_reproducible_python_random() (+5 more)

### Community 5 - "5-Language Corpus Sampling Config"
Cohesion: 0.04
Nodes (48): block_stride, num_blocks, rows_per_sub_block, start_offset, sub_block_offsets, block_sampling, duration_column, hf_config (+40 more)

### Community 6 - "Pipeline CLI Scripts"
Cohesion: 0.07
Nodes (19): main(), parse_args(), main(), parse_args(), _print_headline(), _format_summary_table(), main(), parse_args() (+11 more)

### Community 7 - "Model 1 Clean Experiment Config"
Cohesion: 0.04
Nodes (44): defaults, experiment, family, name, loss, class_weight_mode, effective_num_beta, emotion_loss (+36 more)

### Community 8 - "Model 1 Robust Experiment Config"
Cohesion: 0.04
Nodes (44): defaults, experiment, family, name, loss, class_weight_mode, effective_num_beta, emotion_loss (+36 more)

### Community 9 - "Session Hook and HF Fetcher"
Cohesion: 0.12
Nodes (26): build_summary_instructions(), daily_folder_path(), daily_logs_updated_since(), emit(), get_latest_user_step(), handle_session_start(), handle_stop(), is_wrap_up_message() (+18 more)

### Community 10 - "5-Language Emotion Label Mapping"
Cohesion: 0.06
Nodes (33): _basis_defaults, amused, angry, calm, crying, disappointed, disgusted, excited (+25 more)

### Community 11 - "Research Session Logs and Milestones"
Cohesion: 0.09
Nodes (24): Model 1: Unified Multi-Task SER (5 Languages, 4 Emotions), Model 2: Two-Stage Pipeline (Language ID to Per-Language SER), Model 3: Related-Language Grouped Multi-Task SER, basis-ai/basis-global-emotions Dataset, Multilingual 5-Language Manifest v1 (6,153 Clips), Acoustic and Telephony Channel Augmentation Pipeline, Standardized 16kHz Audio Preprocessing Pipeline, Deterministic Corrupted Eval Matrix v1 (5,100 Rows) (+16 more)

### Community 12 - "Balanced Evaluation and Reporting"
Cohesion: 0.13
Nodes (10): _compact_metrics(), compute_classification_metrics(), evaluate_multitask_predictions(), _pct(), read_predictions_csv(), render_markdown_report(), write_predictions_csv(), evaluate_checkpoint() (+2 more)

### Community 13 - "Acoustic Channel Augmentation Config"
Cohesion: 0.07
Nodes (28): augmentation, apply_prob, channel_eq, enabled, noise, reverb, synthetic_fallback, telephony (+20 more)

### Community 14 - "Clean-Only Augmentation Config"
Cohesion: 0.07
Nodes (27): augmentation, apply_prob, channel_eq, enabled, noise, reverb, synthetic_fallback, telephony (+19 more)

### Community 15 - "Base Project Configuration"
Cohesion: 0.08
Nodes (23): audio, max_duration_sec, mono, normalize_model_input, sample_rate, evaluation, group_by, metrics (+15 more)

### Community 16 - "Project Architecture and Documentation"
Cohesion: 0.13
Nodes (14): Hierarchical YAML Config System (load_config), IS2 Multilingual Speech Emotion Recognition, Multitask Wav2Vec2 SER Model, Research State and Thesis Output Records, Five-Stage SER Data and Training Pipeline, Data Directory Subdirectories, Standard Manifest Schema (Legacy), Experiments Directory Organization (+6 more)

### Community 17 - "Local Debug Experiment Config"
Cohesion: 0.10
Nodes (19): defaults, experiment, family, name, hub, push_best_only, model, backbone (+11 more)

### Community 18 - "Baseline Experiment Config"
Cohesion: 0.13
Nodes (14): defaults, experiment, family, name, model, backbone, family, runtime (+6 more)

### Community 19 - "Proposed Experiment Config"
Cohesion: 0.13
Nodes (14): defaults, experiment, family, name, model, backbone, family, runtime (+6 more)

### Community 20 - "Multilingual Data Template Config"
Cohesion: 0.33
Nodes (5): data, corpora, manifest_dir, speaker_disjoint, splits

## Knowledge Gaps
- **4 isolated node(s):** `ser`, `Model 3: Related-Language Grouped Multi-Task SER`, `basis-ai/basis-global-emotions Dataset`, `Kaggle Runtime Fixes (datasets>=4.0 AudioDecoder & Wav2Vec2 LayerDrop)`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 429 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **3 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `create_tracker()` connect `Reproducibility and Experiment Tracking` to `Multitask SER Model and Training`?**
  _High betweenness centrality (0.017) - this node is a cross-community bridge._
- **What connects `ser`, `Model 3: Related-Language Grouped Multi-Task SER`, `basis-ai/basis-global-emotions Dataset` to the rest of the system?**
  _4 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Audio Preprocessing and Augmentation` be split into smaller, more focused modules?**
  _Cohesion score 0.06653683868873743 - nodes in this community are weakly interconnected._
- **Why does `ManifestAudioDataset` connect `Data Loading and Harmonization` to `Multitask SER Model and Training`, `Balanced Evaluation and Reporting`?**
  _High betweenness centrality (0.015) - this node is a cross-community bridge._
- **Should `Multitask SER Model and Training` be split into smaller, more focused modules?**
  _Cohesion score 0.05443371378402107 - nodes in this community are weakly interconnected._
- **Should `Data Loading and Harmonization` be split into smaller, more focused modules?**
  _Cohesion score 0.05608322026232474 - nodes in this community are weakly interconnected._
- **Should `YAML Config and Test Suite` be split into smaller, more focused modules?**
  _Cohesion score 0.060814383923849816 - nodes in this community are weakly interconnected._
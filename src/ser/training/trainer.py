"""PyTorch training loop shared by Model 1 (multi-task) and Model 2 (language ID + experts).

Model 2 options live under ``training`` and are off by default, which keeps Model 1 runs
unchanged: ``target_language``, ``other_language_ratio``, ``balance_languages``,
``val_conditions``, ``ema_decay`` and ``init_checkpoint``.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from ser.data import (
    AudioBatchCollator,
    ManifestAudioDataset,
    expand_validation_rows,
    read_eval_manifest_rows,
    seed_dataloader_worker,
)
from ser.data.hf_fetcher import resolve_hf_token
from ser.evaluation.inference import resolve_device
from ser.models import MultiTaskSERConfig, build_multitask_ser_model
from ser.training.losses import (
    build_multitask_loss,
    compute_class_weights,
    compute_class_weights_from_manifest,
)
from ser.training.strategy import (
    EarlyStoppingState,
    compute_corpus_sample_weights,
    compute_language_sample_weights,
    cosine_lr_multiplier,
    ema_decay_at,
    expected_label_counts,
    macro_recall,
    quick_epoch_metrics,
    staged_cosine_lr_multiplier,
    tune_logit_prior_tau,
)
from ser.utils import create_tracker, set_seed
from ser.utils.checkpoints import resolve_checkpoint_path

MONITORS = ("val_emo_uar", "val_lang_uar")


class _WeightEma:
    """Exponential moving average of model weights, swapped in for validation and saving."""

    def __init__(self, torch_mod: Any, model: Any, max_decay: float) -> None:
        self._torch = torch_mod
        self._params = list(model.parameters())
        self._shadow = [p.detach().clone() for p in self._params]
        self._max_decay = float(max_decay)
        self._step = 0

    def update(self) -> None:
        decay = ema_decay_at(self._step, self._max_decay)
        self._step += 1
        with self._torch.no_grad():
            self._torch._foreach_lerp_(self._shadow, self._params, 1.0 - decay)

    def swap(self) -> None:
        """Exchange live and averaged weights in place (call twice to restore)."""
        for param, shadow in zip(self._params, self._shadow, strict=True):
            live = param.data.clone()
            param.data.copy_(shadow)
            shadow.copy_(live)


class MultiTaskTrainer:
    """Trainer for Model 1 with 2-stage warmup, mixed precision, and Val UAR selection."""

    def __init__(
        self,
        cfg: dict[str, Any],
        output_dir: str | Path | None = None,
        max_samples: int | None = None,
    ) -> None:
        self.cfg = cfg
        exp_cfg = cfg.get("experiment") or {}
        self.run_name = str(exp_cfg.get("name") or "model1_multitask")
        default_out = Path("experiments/proposed") / self.run_name
        self.output_dir = Path(output_dir) if output_dir else default_out
        train_cfg = cfg.get("training") or {}
        cfg_max = train_cfg.get("max_samples")
        self.max_samples = max_samples if max_samples is not None else (
            int(cfg_max) if cfg_max is not None else None
        )

    def _maybe_upload_checkpoint(self, ckpt_path: Path, summary_path: Path) -> None:
        hub_cfg = self.cfg.get("hub") or {}
        if not bool(hub_cfg.get("push_best_only", False)):
            return
        model_repo = str(hub_cfg.get("model_repo") or "").strip()
        if not model_repo or "${" in model_repo:
            return
        try:
            from huggingface_hub import HfApi
        except ImportError:
            print("Warning: huggingface_hub not installed; skipping Hub upload.")
            return

        token = resolve_hf_token()
        api = HfApi(token=token)
        api.create_repo(
            repo_id=model_repo,
            repo_type="model",
            private=bool(hub_cfg.get("private", True)),
            exist_ok=True,
        )
        api.upload_file(
            path_or_fileobj=str(ckpt_path),
            path_in_repo=f"{self.run_name}/best.pt",
            repo_id=model_repo,
            repo_type="model",
        )
        api.upload_file(
            path_or_fileobj=str(summary_path),
            path_in_repo=f"{self.run_name}/train_history.json",
            repo_id=model_repo,
            repo_type="model",
        )
        print(f"Uploaded best checkpoint to HF Hub: {model_repo}/{self.run_name}/best.pt")

    def fit(self) -> dict[str, Any]:
        """Run full training + validation loop and return summary dict."""
        try:
            import numpy as np
            import torch
            from torch.utils.data import DataLoader, WeightedRandomSampler
        except ImportError as exc:
            raise ImportError(
                'Running training requires `torch` and `transformers`. '
                'Install ML extras on your GPU machine with: pip install -e ".[ml,hf]"'
            ) from exc

        project_cfg = self.cfg.get("project") or {}
        seed = int(project_cfg.get("seed", 42))
        set_seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        data_cfg = self.cfg.get("data") or {}
        manifest_dir = Path(data_cfg.get("manifest_dir", "data/manifests/multilingual_5lang"))
        train_csv = manifest_dir / "train.csv"
        val_csv = manifest_dir / "val.csv"
        if not train_csv.is_file() or not val_csv.is_file():
            raise FileNotFoundError(
                f"Expected train.csv and val.csv inside {manifest_dir}. "
                "Run scripts/prepare_manifests.py first."
            )

        emotion_labels = [str(x) for x in (self.cfg.get("labels") or [])]
        language_labels = [str(x) for x in (data_cfg.get("languages") or [])]
        audio_cfg = self.cfg.get("audio") or {}
        aug_cfg = self.cfg.get("augmentation") or {}
        train_cfg = self.cfg.get("training") or {}
        loss_cfg = self.cfg.get("loss") or {}
        runtime_cfg = self.cfg.get("runtime") or {}

        target_language = str(train_cfg.get("target_language") or "").strip() or None
        if target_language and target_language not in language_labels:
            raise ValueError(
                f"training.target_language {target_language!r} is not in {language_labels}"
            )
        other_language_ratio = float(train_cfg.get("other_language_ratio", 0.0))
        if not 0.0 <= other_language_ratio < 1.0:
            raise ValueError("training.other_language_ratio must be in [0, 1)")
        balance_languages = bool(train_cfg.get("balance_languages", False))
        corpus_balance_power = float(train_cfg.get("corpus_balance_power", 0.5))
        val_conditions = [str(c) for c in (train_cfg.get("val_conditions") or [])]
        monitor = str(train_cfg.get("monitor", "val_emo_uar"))
        if monitor not in MONITORS:
            raise ValueError(f"training.monitor must be one of {MONITORS}, got {monitor!r}")

        train_rows = read_eval_manifest_rows(train_csv)
        val_rows = read_eval_manifest_rows(val_csv)
        epoch_samples = len(train_rows)
        if target_language:
            target_rows = [r for r in train_rows if r["language"] == target_language]
            other_rows = [r for r in train_rows if r["language"] != target_language]
            train_rows = target_rows + (other_rows if other_language_ratio > 0.0 else [])
            val_rows = [r for r in val_rows if r["language"] == target_language]
            if not target_rows or not val_rows:
                raise ValueError(f"No train/val rows for target language {target_language!r}")
            epoch_samples = round(len(target_rows) / (1.0 - other_language_ratio))

        def language_weights(rows: list[dict[str, str]]) -> list[float]:
            return compute_language_sample_weights(
                rows,
                corpus_power=corpus_balance_power,
                target_language=target_language,
                other_language_ratio=other_language_ratio,
                balance_languages=balance_languages,
            )

        # Class weights come from train.csv only: raw counts for Model 1, or the counts the
        # language-aware sampler is expected to draw for Model 2.
        class_weight_mode = str(loss_cfg.get("class_weight_mode", "inverse_freq"))
        class_weight_beta = float(loss_cfg.get("effective_num_beta", 0.999))
        use_language_sampler = bool(target_language or balance_languages)
        if use_language_sampler:
            train_counts = expected_label_counts(
                train_rows, language_weights(train_rows), epoch_samples
            )
            class_weights = compute_class_weights(
                train_counts, labels=emotion_labels, mode=class_weight_mode, beta=class_weight_beta
            )
        else:
            class_weights, train_counts = compute_class_weights_from_manifest(
                train_csv, labels=emotion_labels, mode=class_weight_mode, beta=class_weight_beta
            )

        if self.max_samples is not None and self.max_samples > 0:
            train_rows = train_rows[: self.max_samples]
            val_rows = val_rows[: self.max_samples]
            epoch_samples = min(epoch_samples, len(train_rows))
        val_rows = expand_validation_rows(val_rows, val_conditions, base_seed=seed)

        train_ds: Any = ManifestAudioDataset(
            manifest_path=train_csv,
            audio_cfg=audio_cfg,
            aug_cfg=aug_cfg,
            emotion_labels=emotion_labels,
            language_labels=language_labels,
            is_train=True,
            seed=seed,
            rows=train_rows,
        )
        if train_ds.augmenter is not None and train_ds.augmenter.enabled:
            print(
                f"[Augmentation] Train assets: "
                f"{len(train_ds.augmenter.noise_files)} real noise WAVs, "
                f"{len(train_ds.augmenter.rir_files)} real RIR WAVs "
                "(0 = synthetic fallback)"
            )
        val_ds: Any = ManifestAudioDataset(
            manifest_path=val_csv,
            audio_cfg=audio_cfg,
            aug_cfg=aug_cfg,
            emotion_labels=emotion_labels,
            language_labels=language_labels,
            is_train=False,
            seed=seed,
            rows=val_rows,
            condition_assets="train",  # never select a model on the test noise files
        )
        train_ds.preload_hf_datasets()
        val_ds.preload_hf_datasets()
        active_train_corpora = [row.get("corpus", "") for row in train_rows]

        batch_size = int(train_cfg.get("batch_size", 4))
        num_workers = int(train_cfg.get("num_workers", 2))
        calibrate_logit_prior = bool(train_cfg.get("calibrate_logit_prior", True))
        collator = AudioBatchCollator(return_tensors="pt")
        train_generator = torch.Generator()
        train_generator.manual_seed(seed)

        train_sampler: Any = None
        if use_language_sampler:
            train_sampler = WeightedRandomSampler(
                weights=torch.as_tensor(language_weights(train_rows), dtype=torch.double),
                num_samples=epoch_samples,
                replacement=True,
                generator=train_generator,
            )
        elif corpus_balance_power > 0.0 and len(set(active_train_corpora)) > 1:
            sample_w = compute_corpus_sample_weights(
                active_train_corpora, power=corpus_balance_power
            )
            train_sampler = WeightedRandomSampler(
                weights=torch.as_tensor(sample_w, dtype=torch.double),
                num_samples=len(sample_w),
                replacement=True,
                generator=train_generator,
            )

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=num_workers,
            collate_fn=collator,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_dataloader_worker if num_workers > 0 else None,
            generator=train_generator,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collator,
            pin_memory=torch.cuda.is_available(),
        )

        device = resolve_device(torch, str(runtime_cfg.get("device", "auto")))
        model_cfg = MultiTaskSERConfig.from_dict(self.cfg)
        model = build_multitask_ser_model(model_cfg).to(device)
        init_checkpoint = str(train_cfg.get("init_checkpoint") or "").strip()
        if init_checkpoint:
            payload = torch.load(
                resolve_checkpoint_path(init_checkpoint), map_location=device, weights_only=False
            )
            for key, expected in (
                ("emotion_labels", emotion_labels),
                ("language_labels", language_labels),
            ):
                if list(payload.get(key) or expected) != expected:
                    raise ValueError(f"init_checkpoint has different {key}: {payload.get(key)}")
            model.load_state_dict(payload["model_state_dict"])
            del payload
            print(f"[Init] Warm start from {init_checkpoint}")
        criterion = build_multitask_loss(
            emotion_weights=class_weights,
            emotion_loss=str(loss_cfg.get("emotion_loss", "ce")),
            label_smoothing=float(loss_cfg.get("label_smoothing", 0.05)),
            lang_label_smoothing=float(loss_cfg.get("lang_label_smoothing", 0.05)),
            focal_gamma=float(loss_cfg.get("focal_gamma", 2.0)),
            lang_loss_weight=float(loss_cfg.get("lang_loss_weight", 0.3)),
            emotion_loss_weight=float(loss_cfg.get("emotion_loss_weight", 1.0)),
        ).to(device)

        epochs = int(train_cfg.get("epochs", 15))
        grad_accum = max(1, int(train_cfg.get("grad_accum_steps", 4)))
        freeze_epochs = int(train_cfg.get("freeze_backbone_epochs", 2))
        lr_backbone = float(train_cfg.get("lr_backbone", 2.0e-5))
        lr_head = float(train_cfg.get("lr_head", 2.0e-4))
        weight_decay = float(train_cfg.get("weight_decay", 0.01))
        max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
        warmup_ratio = float(train_cfg.get("warmup_ratio", 0.1))
        mixed_precision = str(train_cfg.get("mixed_precision", "fp16")).strip().lower()

        use_amp = device.type == "cuda" and mixed_precision in ("fp16", "bf16")
        amp_dtype = torch.float16 if mixed_precision == "fp16" else torch.bfloat16
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and mixed_precision == "fp16"))

        param_groups = model.get_parameter_groups(
            lr_backbone=lr_backbone,
            lr_head=lr_head,
            weight_decay=weight_decay,
        )
        optimizer = torch.optim.AdamW(param_groups)
        steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
        total_steps = steps_per_epoch * epochs
        freeze_steps = steps_per_epoch * max(0, min(freeze_epochs, epochs))
        head_warmup_steps = int(total_steps * warmup_ratio)
        unfrozen_steps = max(0, total_steps - freeze_steps)
        backbone_warmup_steps = int(unfrozen_steps * warmup_ratio)
        lr_lambdas = [
            (
                lambda step, fs=freeze_steps, bw=backbone_warmup_steps, ts=total_steps: (
                    staged_cosine_lr_multiplier(step, fs, bw, ts)
                )
            )
            if grp.get("group_name") == "backbone"
            else (
                lambda step, hw=head_warmup_steps, ts=total_steps: cosine_lr_multiplier(
                    step, hw, ts
                )
            )
            for grp in param_groups
        ]
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambdas)

        early_stop = EarlyStoppingState(
            patience=int(train_cfg.get("early_stopping_patience", 5)),
            mode="max",
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        best_ckpt_path = self.output_dir / "best.pt"
        history_path = self.output_dir / "train_history.json"
        history: list[dict[str, Any]] = []
        best_calibration: dict[str, Any] | None = None
        ordered_train_counts = [int(train_counts.get(lbl, 1)) for lbl in emotion_labels]

        def validate() -> dict[str, Any]:
            model.eval()
            val_emo_true: list[int] = []
            val_emo_pred: list[int] = []
            val_emo_logits_list: list[Any] = []
            val_lang_true: list[int] = []
            val_lang_pred: list[int] = []
            val_loss_sum = 0.0
            val_batches = 0
            val_is_clean: list[bool] = []

            with torch.no_grad():
                for batch in val_loader:
                    inputs = batch["input_values"].to(device, non_blocking=True)
                    mask = batch["attention_mask"].to(device, non_blocking=True)
                    emo_y = batch["emotion_labels"].to(device, non_blocking=True)
                    lang_y = batch["language_labels"].to(device, non_blocking=True)

                    with torch.amp.autocast(
                        device_type=device.type,
                        dtype=amp_dtype,
                        enabled=use_amp,
                    ):
                        out = model(inputs, attention_mask=mask)
                        losses = criterion(
                            out["emotion_logits"],
                            out["language_logits"],
                            emo_y,
                            lang_y,
                        )

                    val_loss_sum += float(losses["loss"].detach().item())
                    val_batches += 1
                    val_is_clean.extend(c == "clean" for c in batch["conditions"])
                    val_emo_true.extend(emo_y.cpu().tolist())
                    val_emo_pred.extend(out["emotion_logits"].argmax(dim=-1).cpu().tolist())
                    val_emo_logits_list.append(out["emotion_logits"].detach().float().cpu())
                    val_lang_true.extend(lang_y.cpu().tolist())
                    val_lang_pred.extend(out["language_logits"].argmax(dim=-1).cpu().tolist())

            val_metrics = quick_epoch_metrics(
                val_emo_true,
                val_emo_pred,
                val_lang_true,
                val_lang_pred,
                num_emotions=len(emotion_labels),
            )
            # Rows are scored per acoustic group so clean and degraded audio count equally.
            groups = {"clean": [i for i, c in enumerate(val_is_clean) if c]}
            if not all(val_is_clean):
                groups["corrupted"] = [i for i, c in enumerate(val_is_clean) if not c]
            extra: dict[str, float] = {}
            for name, idx in groups.items():
                extra[f"val_emo_uar_{name}"] = macro_recall(
                    [val_emo_true[i] for i in idx], [val_emo_pred[i] for i in idx]
                )
                extra[f"val_lang_uar_{name}"] = macro_recall(
                    [val_lang_true[i] for i in idx], [val_lang_pred[i] for i in idx]
                )
            score = sum(extra[f"{monitor}_{name}"] for name in groups) / len(groups)
            return {
                "metrics": val_metrics,
                "score": score,
                "extra": extra if val_conditions else {},
                "loss": val_loss_sum / max(1, val_batches),
                "emo_true": val_emo_true,
                "emo_logits": val_emo_logits_list,
            }

        def save_best(epoch: int, val: dict[str, Any]) -> dict[str, Any] | None:
            calibration = None
            if calibrate_logit_prior and val["emo_logits"]:
                calibration = tune_logit_prior_tau(
                    val_logits=np.asarray(
                        torch.cat(val["emo_logits"], dim=0).numpy(), dtype=np.float64
                    ),
                    val_true=val["emo_true"],
                    train_counts=ordered_train_counts,
                )
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_cfg.to_dict(),
                    "model_summary": model.model_summary(),
                    "emotion_labels": emotion_labels,
                    "language_labels": language_labels,
                    "epoch": epoch,
                    "val_metrics": val["metrics"],
                    "emotion_calibration": calibration,
                    "target_language": target_language,
                    "monitor": monitor,
                    "monitor_score": val["score"],
                },
                best_ckpt_path,
            )
            return calibration

        ema_decay = float(train_cfg.get("ema_decay", 0.0))
        ema = _WeightEma(torch, model, ema_decay) if ema_decay > 0.0 else None

        tracker = create_tracker(self.cfg.get("tracking"), run_name=self.run_name)
        global_step = 0

        with tracker:
            tracker.start(
                {
                    "run_name": self.run_name,
                    "model": model_cfg.to_dict(),
                    "model_summary": model.model_summary(),
                    "class_weights": dict(zip(emotion_labels, class_weights, strict=True)),
                    "train_counts": train_counts,
                    "training": train_cfg,
                    "loss": loss_cfg,
                }
            )

            if init_checkpoint:
                # Epoch 0 = the warm start itself, so training can never save something worse.
                val = validate()
                early_stop.update(val["score"], epoch=0)
                best_calibration = save_best(0, val)
                history.append({"epoch": 0, "monitor_score": val["score"], **val["extra"]})
                print(f"[Epoch 00/{epochs}] warm start {monitor}={val['score']:.4f} *BEST*")

            for epoch in range(1, epochs + 1):
                epoch_t0 = time.perf_counter()
                model.set_backbone_trainable(epoch > freeze_epochs)
                model.train()
                optimizer.zero_grad(set_to_none=True)

                running_loss = 0.0
                running_emo_loss = 0.0
                running_lang_loss = 0.0
                n_batches = 0

                for step_idx, batch in enumerate(train_loader, start=1):
                    inputs = batch["input_values"].to(device, non_blocking=True)
                    mask = batch["attention_mask"].to(device, non_blocking=True)
                    emo_y = batch["emotion_labels"].to(device, non_blocking=True)
                    lang_y = batch["language_labels"].to(device, non_blocking=True)

                    with torch.amp.autocast(
                        device_type=device.type,
                        dtype=amp_dtype,
                        enabled=use_amp,
                    ):
                        out = model(inputs, attention_mask=mask)
                        losses = criterion(
                            out["emotion_logits"],
                            out["language_logits"],
                            emo_y,
                            lang_y,
                        )
                        loss = losses["loss"] / float(grad_accum)

                    if not torch.isfinite(loss):
                        tracker.alert(
                            title="Non-finite loss detected",
                            text=f"Epoch {epoch} step {step_idx}: aborting training.",
                            level="ERROR",
                        )
                        raise RuntimeError(f"Non-finite loss at epoch {epoch} step {step_idx}")

                    scaler.scale(loss).backward()
                    running_loss += float(losses["loss"].detach().item())
                    running_emo_loss += float(losses["emotion_loss"].item())
                    running_lang_loss += float(losses["language_loss"].item())
                    n_batches += 1

                    if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        scheduler.step()
                        global_step += 1
                        if ema is not None:
                            ema.update()

                if ema is not None:
                    ema.swap()
                val = validate()
                val_metrics = val["metrics"]
                elapsed = time.perf_counter() - epoch_t0
                bb_lrs = [
                    float(g["lr"])
                    for g in optimizer.param_groups
                    if g.get("group_name") == "backbone"
                ]
                hd_lrs = [
                    float(g["lr"])
                    for g in optimizer.param_groups
                    if g.get("group_name") == "head"
                ]
                epoch_record = {
                    "epoch": epoch,
                    "backbone_trainable": epoch > freeze_epochs,
                    "train_loss": running_loss / max(1, n_batches),
                    "train_emo_loss": running_emo_loss / max(1, n_batches),
                    "train_lang_loss": running_lang_loss / max(1, n_batches),
                    "val_loss": val["loss"],
                    "val_emo_uar": val_metrics["emo_uar"],
                    "val_emo_macro_f1": val_metrics["emo_macro_f1"],
                    "val_emo_wa": val_metrics["emo_wa"],
                    "val_lang_acc": val_metrics["lang_acc"],
                    "lr_backbone": bb_lrs[0] if bb_lrs else 0.0,
                    "lr_head": hd_lrs[-1] if hd_lrs else float(optimizer.param_groups[-1]["lr"]),
                    "elapsed_sec": round(elapsed, 2),
                    **val["extra"],
                }
                history.append(epoch_record)
                tracker.log_metrics(
                    {k: float(v) for k, v in epoch_record.items() if isinstance(v, (int, float))},
                    step=global_step,
                )

                is_best, should_stop = early_stop.update(val["score"], epoch=epoch)
                print(
                    f"[Epoch {epoch:02d}/{epochs}] "
                    f"train_loss={epoch_record['train_loss']:.4f} | "
                    f"val_uar={val_metrics['emo_uar']:.4f} | "
                    f"val_f1={val_metrics['emo_macro_f1']:.4f} | "
                    f"val_lang_acc={val_metrics['lang_acc']:.4f} | "
                    f"{monitor}={val['score']:.4f}"
                    f"{' *BEST*' if is_best else ''}"
                )

                if is_best:
                    best_calibration = save_best(epoch, val)
                if ema is not None:
                    ema.swap()

                if should_stop:
                    tracker.alert(
                        title="Early stopping triggered",
                        text=(
                            f"No {monitor} improvement for {early_stop.patience} epochs. "
                            f"Best={early_stop.best_score:.4f} at epoch {early_stop.best_epoch}"
                        ),
                        level="INFO",
                    )
                    break

        summary = {
            "run_name": self.run_name,
            "best_epoch": early_stop.best_epoch,
            "monitor": monitor,
            "best_score": early_stop.best_score,
            "best_val_emo_uar": early_stop.best_score if monitor == "val_emo_uar" else None,
            "target_language": target_language,
            "init_checkpoint": init_checkpoint or None,
            "emotion_calibration": best_calibration,
            "checkpoint_path": str(best_ckpt_path),
            "model_summary": model.model_summary(),
            "class_weights": dict(zip(emotion_labels, class_weights, strict=True)),
            "history": history,
        }
        history_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if best_ckpt_path.is_file():
            self._maybe_upload_checkpoint(best_ckpt_path, history_path)
        return summary

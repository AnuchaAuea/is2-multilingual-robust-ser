"""PyTorch training loop for Model 1 (Unified Multi-Task SER) with Trackio & HF Hub sync."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from ser.data import AudioBatchCollator, ManifestAudioDataset, seed_dataloader_worker
from ser.data.hf_fetcher import resolve_hf_token
from ser.models import MultiTaskSERConfig, build_multitask_ser_model
from ser.training.losses import build_multitask_loss, compute_class_weights_from_manifest
from ser.training.strategy import (
    EarlyStoppingState,
    compute_corpus_sample_weights,
    cosine_lr_multiplier,
    quick_epoch_metrics,
    staged_cosine_lr_multiplier,
    tune_logit_prior_tau,
)
from ser.utils import create_tracker, set_seed


def _resolve_device(torch_mod: Any, requested: str) -> Any:
    req = str(requested or "auto").strip().lower()
    if req == "auto":
        if torch_mod.cuda.is_available():
            return torch_mod.device("cuda")
        if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
            return torch_mod.device("mps")
        return torch_mod.device("cpu")
    return torch_mod.device(req)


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
            from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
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

        # Compute class weights strictly from train.csv
        class_weight_mode = str(loss_cfg.get("class_weight_mode", "inverse_freq"))
        class_weights, train_counts = compute_class_weights_from_manifest(
            train_csv,
            labels=emotion_labels,
            mode=class_weight_mode,
            beta=float(loss_cfg.get("effective_num_beta", 0.999)),
        )

        train_ds: Any = ManifestAudioDataset(
            manifest_path=train_csv,
            audio_cfg=audio_cfg,
            aug_cfg=aug_cfg,
            emotion_labels=emotion_labels,
            language_labels=language_labels,
            is_train=True,
            seed=seed,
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
        )

        if self.max_samples is not None and self.max_samples > 0:
            train_indices = list(range(min(len(train_ds), self.max_samples)))
            val_indices = list(range(min(len(val_ds), self.max_samples)))
            train_ds.preload_hf_datasets(train_indices)
            val_ds.preload_hf_datasets(val_indices)
            active_train_corpora = [train_ds.rows[i].get("corpus", "") for i in train_indices]
            train_ds = Subset(train_ds, train_indices)
            val_ds = Subset(val_ds, val_indices)
        else:
            train_ds.preload_hf_datasets()
            val_ds.preload_hf_datasets()
            active_train_corpora = [row.get("corpus", "") for row in train_ds.rows]

        batch_size = int(train_cfg.get("batch_size", 4))
        num_workers = int(train_cfg.get("num_workers", 2))
        corpus_balance_power = float(train_cfg.get("corpus_balance_power", 0.5))
        calibrate_logit_prior = bool(train_cfg.get("calibrate_logit_prior", True))
        collator = AudioBatchCollator(return_tensors="pt")
        train_generator = torch.Generator()
        train_generator.manual_seed(seed)

        train_sampler: Any = None
        if corpus_balance_power > 0.0 and len(set(active_train_corpora)) > 1:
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

        device = _resolve_device(torch, str(runtime_cfg.get("device", "auto")))
        model_cfg = MultiTaskSERConfig.from_dict(self.cfg)
        model = build_multitask_ser_model(model_cfg).to(device)
        criterion = build_multitask_loss(
            emotion_weights=class_weights,
            emotion_loss=str(loss_cfg.get("emotion_loss", "ce")),
            label_smoothing=float(loss_cfg.get("label_smoothing", 0.05)),
            lang_label_smoothing=float(loss_cfg.get("lang_label_smoothing", 0.05)),
            focal_gamma=float(loss_cfg.get("focal_gamma", 2.0)),
            lang_loss_weight=float(loss_cfg.get("lang_loss_weight", 0.3)),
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

                # Validation pass
                model.eval()
                val_emo_true: list[int] = []
                val_emo_pred: list[int] = []
                val_emo_logits_list: list[Any] = []
                val_lang_true: list[int] = []
                val_lang_pred: list[int] = []
                val_loss_sum = 0.0
                val_batches = 0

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
                    "val_loss": val_loss_sum / max(1, val_batches),
                    "val_emo_uar": val_metrics["emo_uar"],
                    "val_emo_macro_f1": val_metrics["emo_macro_f1"],
                    "val_emo_wa": val_metrics["emo_wa"],
                    "val_lang_acc": val_metrics["lang_acc"],
                    "lr_backbone": bb_lrs[0] if bb_lrs else 0.0,
                    "lr_head": hd_lrs[-1] if hd_lrs else float(optimizer.param_groups[-1]["lr"]),
                    "elapsed_sec": round(elapsed, 2),
                }
                history.append(epoch_record)
                tracker.log_metrics(
                    {k: float(v) for k, v in epoch_record.items() if isinstance(v, (int, float))},
                    step=global_step,
                )

                is_best, should_stop = early_stop.update(val_metrics["emo_uar"], epoch=epoch)
                print(
                    f"[Epoch {epoch:02d}/{epochs}] "
                    f"train_loss={epoch_record['train_loss']:.4f} | "
                    f"val_uar={val_metrics['emo_uar']:.4f} | "
                    f"val_f1={val_metrics['emo_macro_f1']:.4f} | "
                    f"val_lang_acc={val_metrics['lang_acc']:.4f}"
                    f"{' *BEST*' if is_best else ''}"
                )

                if is_best:
                    if calibrate_logit_prior and val_emo_logits_list:
                        val_logits_np = torch.cat(val_emo_logits_list, dim=0).numpy()
                        best_calibration = tune_logit_prior_tau(
                            val_logits=np.asarray(val_logits_np, dtype=np.float64),
                            val_true=val_emo_true,
                            train_counts=ordered_train_counts,
                        )
                    else:
                        best_calibration = None
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "model_config": model_cfg.to_dict(),
                            "model_summary": model.model_summary(),
                            "emotion_labels": emotion_labels,
                            "language_labels": language_labels,
                            "epoch": epoch,
                            "val_metrics": val_metrics,
                            "emotion_calibration": best_calibration,
                        },
                        best_ckpt_path,
                    )

                if should_stop:
                    tracker.alert(
                        title="Early stopping triggered",
                        text=(
                            f"No Val Emotion UAR improvement for {early_stop.patience} epochs. "
                            f"Best UAR={early_stop.best_score:.4f} at epoch {early_stop.best_epoch}"
                        ),
                        level="INFO",
                    )
                    break

        summary = {
            "run_name": self.run_name,
            "best_epoch": early_stop.best_epoch,
            "best_val_emo_uar": early_stop.best_score,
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

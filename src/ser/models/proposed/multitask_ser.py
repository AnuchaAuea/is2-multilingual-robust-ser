"""Model 1: Unified Dual-Head Multi-Task SER (Wav2Vec2-XLS-R + Emotion & Language Heads).

``MultiTaskSERConfig`` is pure Python and safe to import on Mac M4 without PyTorch.
PyTorch/Transformers classes are constructed lazily inside ``build_multitask_ser_model``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class MultiTaskSERConfig:
    """Serializable configuration for Model 1 (Unified Multi-Task SER)."""

    backbone: str = "facebook/wav2vec2-xls-r-300m"
    num_emotions: int = 4
    num_languages: int = 5
    dropout: float = 0.2
    emo_hidden_dim: int = 256
    lang_hidden_dim: int = 128
    pooling: str = "attentive_stats"
    attn_dim: int = 128
    mask_time_prob: float = 0.05
    mask_feature_prob: float = 0.05
    use_weighted_layer_sum: bool = True
    freeze_feature_encoder: bool = True
    gradient_checkpointing: bool = True
    freeze_lower_layers: int = 0

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> MultiTaskSERConfig:
        raw = cfg or {}
        model_cfg = raw.get("model", raw) if isinstance(raw, dict) else {}
        labels = raw.get("labels") if isinstance(raw, dict) else None
        data_cfg = raw.get("data") if isinstance(raw, dict) else None
        languages = data_cfg.get("languages") if isinstance(data_cfg, dict) else None

        num_emotions = int(
            model_cfg.get("num_emotions", len(labels) if isinstance(labels, list) and labels else 4)
        )
        num_languages = int(
            model_cfg.get(
                "num_languages",
                len(languages) if isinstance(languages, list) and languages else 5,
            )
        )
        pooling = str(model_cfg.get("pooling", cls.pooling)).strip().lower()
        if pooling not in ("attentive_stats", "mean_std"):
            raise ValueError(
                f"Unsupported pooling {pooling!r}; expected 'attentive_stats' or 'mean_std'"
            )
        return cls(
            backbone=str(model_cfg.get("backbone", cls.backbone)),
            num_emotions=num_emotions,
            num_languages=num_languages,
            dropout=float(model_cfg.get("dropout", cls.dropout)),
            emo_hidden_dim=int(model_cfg.get("emo_hidden_dim", cls.emo_hidden_dim)),
            lang_hidden_dim=int(model_cfg.get("lang_hidden_dim", cls.lang_hidden_dim)),
            pooling=pooling,
            attn_dim=int(model_cfg.get("attn_dim", cls.attn_dim)),
            mask_time_prob=float(model_cfg.get("mask_time_prob", cls.mask_time_prob)),
            mask_feature_prob=float(model_cfg.get("mask_feature_prob", cls.mask_feature_prob)),
            use_weighted_layer_sum=bool(
                model_cfg.get("use_weighted_layer_sum", cls.use_weighted_layer_sum)
            ),
            freeze_feature_encoder=bool(
                model_cfg.get("freeze_feature_encoder", cls.freeze_feature_encoder)
            ),
            gradient_checkpointing=bool(
                model_cfg.get("gradient_checkpointing", cls.gradient_checkpointing)
            ),
            freeze_lower_layers=int(
                model_cfg.get("freeze_lower_layers", cls.freeze_lower_layers)
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_multitask_ser_model(cfg: MultiTaskSERConfig) -> Any:
    """Instantiate the PyTorch ``MultiTaskSERModel`` (lazy-imports ``torch`` & ``transformers``)."""
    try:
        import torch
        import torch.nn as nn
        from transformers import AutoConfig, AutoModel
    except ImportError as exc:
        raise ImportError(
            "Building MultiTaskSERModel requires `torch` and `transformers`. "
            'Install ML extras with: pip install -e ".[ml,hf]"'
        ) from exc

    class MultiTaskSERModel(nn.Module):
        """Shared SSL encoder + learnable weighted layer sum + masked mean/std + dual heads."""

        def __init__(self, model_cfg: MultiTaskSERConfig) -> None:
            super().__init__()
            self.cfg = model_cfg
            self._backbone_trainable = True

            hf_cfg = AutoConfig.from_pretrained(model_cfg.backbone)
            # Disable stochastic layerdrop so hidden_states count stays fixed for weighted sum.
            if hasattr(hf_cfg, "layerdrop"):
                hf_cfg.layerdrop = 0.0
            # Enable built-in Wav2Vec2 SpecAugment regularization during training.
            if hasattr(hf_cfg, "apply_spec_augment"):
                hf_cfg.apply_spec_augment = (
                    model_cfg.mask_time_prob > 0.0 or model_cfg.mask_feature_prob > 0.0
                )
            if hasattr(hf_cfg, "mask_time_prob"):
                hf_cfg.mask_time_prob = float(model_cfg.mask_time_prob)
            if hasattr(hf_cfg, "mask_feature_prob"):
                hf_cfg.mask_feature_prob = float(model_cfg.mask_feature_prob)
            self.backbone = AutoModel.from_pretrained(model_cfg.backbone, config=hf_cfg)

            if model_cfg.freeze_feature_encoder and hasattr(
                self.backbone, "freeze_feature_encoder"
            ):
                self.backbone.freeze_feature_encoder()
            if model_cfg.gradient_checkpointing and hasattr(
                self.backbone, "gradient_checkpointing_enable"
            ):
                self.backbone.gradient_checkpointing_enable()

            hidden_size = int(getattr(self.backbone.config, "hidden_size", 1024))
            num_layers = int(getattr(self.backbone.config, "num_hidden_layers", 24)) + 1

            if model_cfg.use_weighted_layer_sum:
                self.layer_weights = nn.Parameter(torch.zeros(num_layers))
            else:
                self.layer_weights = None

            if model_cfg.pooling == "attentive_stats":
                self.attn_pool: nn.Module | None = nn.Sequential(
                    nn.Linear(hidden_size, model_cfg.attn_dim),
                    nn.Tanh(),
                    nn.Linear(model_cfg.attn_dim, 1),
                )
            else:
                self.attn_pool = None

            pooled_dim = hidden_size * 2  # (attentive) masked mean + std
            self.emotion_head = nn.Sequential(
                nn.LayerNorm(pooled_dim),
                nn.Dropout(model_cfg.dropout),
                nn.Linear(pooled_dim, model_cfg.emo_hidden_dim),
                nn.GELU(),
                nn.Dropout(model_cfg.dropout),
                nn.Linear(model_cfg.emo_hidden_dim, model_cfg.num_emotions),
            )
            self.language_head = nn.Sequential(
                nn.LayerNorm(pooled_dim),
                nn.Dropout(model_cfg.dropout),
                nn.Linear(pooled_dim, model_cfg.lang_hidden_dim),
                nn.GELU(),
                nn.Dropout(model_cfg.dropout),
                nn.Linear(model_cfg.lang_hidden_dim, model_cfg.num_languages),
            )

        def set_backbone_trainable(self, trainable: bool) -> None:
            """Toggle Transformer backbone gradients while honoring ``freeze_feature_encoder``."""
            self._backbone_trainable = bool(trainable)
            for param in self.backbone.parameters():
                param.requires_grad = trainable
            if trainable:
                if self.cfg.freeze_feature_encoder and hasattr(
                    self.backbone, "freeze_feature_encoder"
                ):
                    self.backbone.freeze_feature_encoder()
                if self.cfg.gradient_checkpointing and hasattr(
                    self.backbone, "gradient_checkpointing_enable"
                ):
                    if self.cfg.freeze_lower_layers > 0:
                        # Reentrant checkpointing drops all gradients when a block's inputs do
                        # not require grad, which is the case right above a frozen stack.
                        self.backbone.gradient_checkpointing_enable(
                            gradient_checkpointing_kwargs={"use_reentrant": False}
                        )
                    else:
                        self.backbone.gradient_checkpointing_enable()
                self._freeze_lower_layers()
            else:
                if hasattr(self.backbone, "gradient_checkpointing_disable"):
                    self.backbone.gradient_checkpointing_disable()

        def _freeze_lower_layers(self) -> None:
            count = int(self.cfg.freeze_lower_layers)
            if count <= 0:
                return
            encoder = self.backbone.encoder
            if count >= len(encoder.layers):
                raise ValueError(
                    f"freeze_lower_layers={count} leaves no trainable layer "
                    f"(backbone has {len(encoder.layers)})"
                )
            for module in (
                self.backbone.feature_projection,
                encoder.pos_conv_embed,
                *encoder.layers[:count],
            ):
                for param in module.parameters():
                    param.requires_grad = False
            if getattr(self.backbone, "masked_spec_embed", None) is not None:
                self.backbone.masked_spec_embed.requires_grad = False

        def get_parameter_groups(
            self,
            lr_backbone: float,
            lr_head: float,
            weight_decay: float = 0.01,
        ) -> list[dict[str, Any]]:
            """Build differential-LR AdamW parameter groups excluding bias/LayerNorm from decay."""
            no_decay_tokens = ("bias", "LayerNorm.weight", "layer_norm.weight")
            bb_decay, bb_no_decay, hd_decay, hd_no_decay = [], [], [], []

            for name, param in self.named_parameters():
                is_backbone = name.startswith("backbone.")
                skip_decay = any(tok in name for tok in no_decay_tokens) or param.ndim <= 1
                if is_backbone:
                    (bb_no_decay if skip_decay else bb_decay).append(param)
                else:
                    (hd_no_decay if skip_decay else hd_decay).append(param)

            groups: list[dict[str, Any]] = []
            if bb_decay:
                groups.append(
                    {
                        "params": bb_decay,
                        "lr": lr_backbone,
                        "weight_decay": weight_decay,
                        "group_name": "backbone",
                    }
                )
            if bb_no_decay:
                groups.append(
                    {
                        "params": bb_no_decay,
                        "lr": lr_backbone,
                        "weight_decay": 0.0,
                        "group_name": "backbone",
                    }
                )
            if hd_decay:
                groups.append(
                    {
                        "params": hd_decay,
                        "lr": lr_head,
                        "weight_decay": weight_decay,
                        "group_name": "head",
                    }
                )
            if hd_no_decay:
                groups.append(
                    {
                        "params": hd_no_decay,
                        "lr": lr_head,
                        "weight_decay": 0.0,
                        "group_name": "head",
                    }
                )
            return groups

        def _masked_stats_pool(
            self,
            hidden_states: Any,
            attention_mask: Any | None,
        ) -> Any:
            bsz, seq_len, _ = hidden_states.shape
            if attention_mask is None:
                feat_mask = torch.ones(
                    (bsz, seq_len),
                    dtype=torch.bool,
                    device=hidden_states.device,
                )
            elif hasattr(self.backbone, "_get_feature_vector_attention_mask"):
                feat_mask = self.backbone._get_feature_vector_attention_mask(
                    seq_len, attention_mask
                ).to(dtype=torch.bool)
            else:
                feat_mask = torch.ones(
                    (bsz, seq_len),
                    dtype=torch.bool,
                    device=hidden_states.device,
                )

            if self.attn_pool is not None:
                # Compute masked attention softmax in float32 for fp16 AMP stability
                scores = self.attn_pool(hidden_states).squeeze(-1).float()
                scores = scores.masked_fill(~feat_mask, -1e9)
                alpha = torch.softmax(scores, dim=1).unsqueeze(-1).to(hidden_states.dtype)
                mean = (hidden_states * alpha).sum(dim=1)
                var = (((hidden_states - mean.unsqueeze(1)) ** 2) * alpha).sum(dim=1)
                std = torch.sqrt(var.clamp(min=1e-6))
                return torch.cat([mean, std], dim=-1)

            mask = feat_mask.unsqueeze(-1).to(hidden_states.dtype)
            denom = mask.sum(dim=1).clamp(min=1.0)
            mean = (hidden_states * mask).sum(dim=1) / denom
            var = (((hidden_states - mean.unsqueeze(1)) ** 2) * mask).sum(dim=1) / denom
            std = torch.sqrt(var.clamp(min=1e-6))
            return torch.cat([mean, std], dim=-1)

        def forward(
            self,
            input_values: Any,
            attention_mask: Any | None = None,
        ) -> dict[str, Any]:
            use_no_grad = not self._backbone_trainable
            ctx = torch.no_grad() if use_no_grad else torch.enable_grad()
            with ctx:
                outputs = self.backbone(
                    input_values=input_values,
                    attention_mask=attention_mask,
                    output_hidden_states=self.layer_weights is not None,
                )
            if self.layer_weights is not None and outputs.hidden_states is not None:
                stacked = torch.stack(outputs.hidden_states, dim=0)  # (L, B, T, H)
                if use_no_grad:
                    stacked = stacked.detach()
                weights = self.layer_weights[: stacked.shape[0]]
                norm_w = torch.softmax(weights, dim=0).view(-1, 1, 1, 1)
                hidden = (stacked * norm_w).sum(dim=0)
            else:
                hidden = outputs.last_hidden_state
                if use_no_grad:
                    hidden = hidden.detach()

            embedding = self._masked_stats_pool(hidden, attention_mask)
            return {
                "emotion_logits": self.emotion_head(embedding),
                "language_logits": self.language_head(embedding),
                "embedding": embedding,
            }

        def model_summary(self) -> dict[str, Any]:
            total = sum(p.numel() for p in self.parameters())
            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            return {
                "backbone": self.cfg.backbone,
                "params_total": int(total),
                "params_trainable": int(trainable),
            }

    return MultiTaskSERModel(cfg)

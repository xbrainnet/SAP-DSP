"""Top-level SAP-DSP model."""

from __future__ import annotations

from typing import Dict, Optional, Tuple
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .components import (
    DualManifoldPrompt,
    LowLevelStatsEncoder,
    ProjectionHead,
    StructureAwareRoutingGate,
    StructuralArtifactPrior,
)
from .vit_prompt_backbone import PromptableViT

def _get_cfg(cfg: Dict, key: str, default=None):
    current = cfg
    for part in key.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current



class LayerTransitionHead(nn.Module):
    """Layer-transition discrepancy head used as a SAP-DSP auxiliary branch."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int = 4,
        select_k: int = 0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_layers = max(1, int(num_layers))
        self.select_k = max(1, min(int(select_k or self.num_layers), self.num_layers))
        self.num_choices = max(1, self.num_layers - self.select_k + 1)
        self.hidden_dim = hidden_dim
        self.input_proj = nn.Linear(in_dim, hidden_dim) if in_dim != hidden_dim else nn.Identity()
        self.selector_logits = nn.Parameter(torch.zeros(self.num_choices))
        self.origin_pos_embedding = nn.Parameter(torch.zeros(1, self.select_k, hidden_dim))
        self.delta_pos_embedding = nn.Parameter(torch.zeros(1, max(1, self.select_k - 1), hidden_dim))
        self.origin_cls = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.delta_cls = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=8,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.fuser = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Linear(2 * hidden_dim, out_dim),
            nn.GELU(),
            nn.LayerNorm(out_dim),
            nn.Linear(out_dim, out_dim),
        )
        nn.init.trunc_normal_(self.origin_pos_embedding, std=0.02)
        nn.init.trunc_normal_(self.delta_pos_embedding, std=0.02)
        nn.init.trunc_normal_(self.origin_cls, std=0.02)
        nn.init.trunc_normal_(self.delta_cls, std=0.02)

    def _select_window(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.shape[1] <= self.select_k:
            return tokens
        windows = [tokens[:, index : index + self.select_k] for index in range(self.num_choices)]
        stacked = torch.stack(windows, dim=1)
        weights = torch.softmax(self.selector_logits, dim=0).to(dtype=tokens.dtype, device=tokens.device)
        return (stacked * weights.view(1, self.num_choices, 1, 1)).sum(dim=1)

    def _encode_sequence(
        self,
        tokens: torch.Tensor,
        pos_embedding: torch.Tensor,
        cls_token: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, length, _ = tokens.shape
        position = pos_embedding[:, :length].to(dtype=tokens.dtype, device=tokens.device)
        cls = cls_token.to(dtype=tokens.dtype, device=tokens.device).expand(batch_size, -1, -1)
        encoded = self.encoder(torch.cat([cls, tokens + position], dim=1))
        return encoded[:, 0]

    def forward(self, layer_cls: torch.Tensor) -> torch.Tensor:
        origin_tokens = self._select_window(self.input_proj(layer_cls))
        if origin_tokens.shape[1] > 1:
            delta_tokens = origin_tokens[:, 1:] - origin_tokens[:, :-1]
        else:
            delta_tokens = torch.zeros_like(origin_tokens)
        origin_feature = self._encode_sequence(origin_tokens, self.origin_pos_embedding, self.origin_cls)
        delta_feature = self._encode_sequence(delta_tokens, self.delta_pos_embedding, self.delta_cls)
        feature = self.fuser(torch.cat([origin_feature, delta_feature], dim=-1))
        return F.normalize(feature, dim=-1)


class SAPDSP(nn.Module):
    """Structural Artifact Prior Guided Dual-Manifold Prompting model."""

    def __init__(self, cfg: Dict):
        super().__init__()
        self.cfg = cfg
        self.prior_dim = int(_get_cfg(cfg, "prompt.prior_dim", 256))
        self.proj_dim = int(_get_cfg(cfg, "projection.proj_dim", 512))

        self.texture_only = bool(_get_cfg(cfg, "ablation.texture_only", False))
        self.structure_only = bool(_get_cfg(cfg, "ablation.structure_only", False))
        self.disable_structural_prior = bool(_get_cfg(cfg, "ablation.disable_structural_prior", False))
        self.disable_artifact_pretraining = bool(_get_cfg(cfg, "ablation.disable_artifact_pretraining", False))
        self.disable_prompt_modulation = bool(
            _get_cfg(cfg, "ablation.disable_prompt_modulation", _get_cfg(cfg, "prompt.disable_prompt_modulation", False))
        )
        self.use_low_level_stats = bool(_get_cfg(cfg, "model.use_low_level_stats", False))
        self.low_level_stats_to_gate = bool(_get_cfg(cfg, "model.low_level_stats_to_gate", False))
        self.use_transition_head = bool(_get_cfg(cfg, "model.use_transition_head", False))
        self.transition_layers = int(_get_cfg(cfg, "model.transition_layers", 4))
        self.transition_dropout = float(_get_cfg(cfg, "model.transition_dropout", 0.1))
        self.transition_select_k = int(_get_cfg(cfg, "model.transition_select_k", 0))
        self.transition_layer_start = _get_cfg(cfg, "model.transition_layer_start", None)
        self.transition_layer_end = _get_cfg(cfg, "model.transition_layer_end", None)
        self.detach_transition_layers = bool(_get_cfg(cfg, "model.detach_transition_layers", True))
        self.transition_source = str(_get_cfg(cfg, "model.transition_source", "sap_backbone")).strip().lower()
        self.use_external_transition_backbone = self.use_transition_head and self.transition_source in {
            "clip_l",
            "clip-l",
            "external_clip_l",
        }

        self.structural_prior = StructuralArtifactPrior(out_dim=self.prior_dim)
        self.backbone = PromptableViT(
            model_name=_get_cfg(cfg, "model.backbone", "vit_base_patch16_224"),
            pretrained=bool(_get_cfg(cfg, "model.pretrained", True)),
            freeze_backbone=bool(_get_cfg(cfg, "model.freeze_backbone", True)),
            unfreeze_last_k_blocks=int(_get_cfg(cfg, "model.unfreeze_last_k_blocks", 0)),
            openai_clip_checkpoint=str(_get_cfg(cfg, "model.openai_clip_checkpoint", "")),
        )
        self._load_artifact_pretrained_backbone()
        backbone_dim = self.backbone.embed_dim
        self.dual_prompt = DualManifoldPrompt(
            prompt_dim=backbone_dim,
            num_texture_tokens=int(_get_cfg(cfg, "prompt.num_texture_tokens", 8)),
            num_structure_tokens=int(_get_cfg(cfg, "prompt.num_structure_tokens", 8)),
            prior_dim=self.prior_dim,
            prompt_init_std=float(_get_cfg(cfg, "prompt.prompt_init_std", 0.02)),
            disable_prior_modulation=self.disable_prompt_modulation,
        )

        hidden_dim = int(_get_cfg(cfg, "projection.hidden_dim", 512))
        self.texture_proj = ProjectionHead(backbone_dim, hidden_dim=hidden_dim, out_dim=self.proj_dim)
        self.structure_proj = ProjectionHead(backbone_dim, hidden_dim=hidden_dim, out_dim=self.proj_dim)
        self.low_level_prior = (
            LowLevelStatsEncoder(
                out_dim=self.proj_dim,
                hidden_dim=int(_get_cfg(cfg, "model.low_level_hidden_dim", 256)),
            )
            if self.use_low_level_stats
            else None
        )
        self.routing_gate = StructureAwareRoutingGate(
            feature_dim=self.proj_dim,
            prior_dim=self.prior_dim,
            extra_stats_dim=LowLevelStatsEncoder.stats_dim if self.use_low_level_stats and self.low_level_stats_to_gate else 0,
            hidden_dim=int(_get_cfg(cfg, "routing.hidden_dim", 256)),
            disable_routing_gate=bool(
                _get_cfg(cfg, "ablation.disable_routing_gate", _get_cfg(cfg, "routing.disable_routing_gate", False))
            ),
        )
        self.low_level_fuser = (
            nn.Sequential(
                nn.Linear(2 * self.proj_dim, self.proj_dim),
                nn.GELU(),
                nn.LayerNorm(self.proj_dim),
                nn.Linear(self.proj_dim, self.proj_dim),
            )
            if self.use_low_level_stats
            else None
        )
        if self.low_level_fuser is not None:
            nn.init.zeros_(self.low_level_fuser[-1].weight)
            nn.init.zeros_(self.low_level_fuser[-1].bias)

        self.classifier_fused = nn.Linear(self.proj_dim, 2)
        self.classifier_texture = nn.Linear(self.proj_dim, 2)
        self.classifier_structure = nn.Linear(self.proj_dim, 2)
        self.classifier_low_level = nn.Linear(self.proj_dim, 2) if self.use_low_level_stats else None

        if self.use_transition_head:
            rng_state = torch.get_rng_state()
            self.transition_backbone = None
            transition_dim = backbone_dim
            if self.use_external_transition_backbone:
                self.transition_backbone = PromptableViT(
                    model_name=str(_get_cfg(cfg, "model.transition_backbone", "vit_large_patch14_clip_quickgelu_224")),
                    pretrained=False,
                    freeze_backbone=True,
                    unfreeze_last_k_blocks=0,
                    openai_clip_checkpoint=str(_get_cfg(cfg, "model.transition_openai_clip_checkpoint", "")),
                )
                self.transition_backbone.requires_grad_(False)
                self.transition_backbone.eval()
                transition_dim = self.transition_backbone.embed_dim
            self.transition_texture_head = LayerTransitionHead(
                transition_dim,
                hidden_dim=hidden_dim,
                out_dim=self.proj_dim,
                num_layers=self.transition_layers,
                select_k=self.transition_select_k,
                dropout=self.transition_dropout,
            )
            self.transition_structure_head = (
                None
                if self.use_external_transition_backbone
                else LayerTransitionHead(
                    transition_dim,
                    hidden_dim=hidden_dim,
                    out_dim=self.proj_dim,
                    num_layers=self.transition_layers,
                    select_k=self.transition_select_k,
                    dropout=self.transition_dropout,
                )
            )
            self.transition_fuser = (
                None
                if self.use_external_transition_backbone
                else nn.Sequential(
                    nn.Linear(2 * self.proj_dim, self.proj_dim),
                    nn.GELU(),
                    nn.LayerNorm(self.proj_dim),
                    nn.Linear(self.proj_dim, self.proj_dim),
                )
            )
            self.classifier_transition = nn.Linear(self.proj_dim, 2)
            torch.set_rng_state(rng_state)
        else:
            self.transition_backbone = None
            self.transition_texture_head = None
            self.transition_structure_head = None
            self.transition_fuser = None
            self.classifier_transition = None

    def _load_artifact_pretrained_backbone(self) -> None:
        """Load image-encoder weights from Stage-1 artifact pretraining if available."""

        checkpoint_path = _get_cfg(self.cfg, "model.artifact_pretrained_checkpoint", "")
        if self.disable_artifact_pretraining or not checkpoint_path:
            return
        path = Path(checkpoint_path)
        if not path.exists():
            return
        checkpoint = torch.load(path, map_location="cpu")
        state_dict = checkpoint.get("model", checkpoint)
        backbone_state = {}
        for key, value in state_dict.items():
            if key.startswith("image_encoder."):
                backbone_state[key[len("image_encoder.") :]] = value
            elif key.startswith("backbone."):
                backbone_state[key[len("backbone.") :]] = value
        if backbone_state:
            self.backbone.load_state_dict(backbone_state, strict=False)

    def _zero_prior(self, image: torch.Tensor):
        batch_size, _, height, width = image.shape
        prior_map = image.new_zeros(batch_size, 1, height, width)
        prior_vec = image.new_zeros(batch_size, self.prior_dim)
        prior_stats = image.new_zeros(batch_size, 8)
        return prior_map, prior_vec, prior_stats

    def _forward_external_transition_layers(self, image: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.use_external_transition_backbone or self.transition_backbone is None:
            return None
        prompt_tokens = image.new_zeros(image.shape[0], 0, self.transition_backbone.embed_dim)
        was_training = self.transition_backbone.training
        self.transition_backbone.eval()
        with torch.no_grad():
            _feature, layer_cls = self.transition_backbone.forward_features_with_prompt(
                image,
                prompt_tokens,
                return_layer_cls=True,
                layer_cls_count=self.transition_layers,
                layer_cls_start=self.transition_layer_start,
                layer_cls_end=self.transition_layer_end,
            )
        if was_training:
            self.transition_backbone.train()
        return layer_cls

    def _forward_prompt_branch(
        self, image: torch.Tensor, prompt_tokens: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.use_transition_head and not self.use_external_transition_backbone:
            feature, layer_cls = self.backbone.forward_features_with_prompt(
                image,
                prompt_tokens,
                return_layer_cls=True,
                layer_cls_count=self.transition_layers,
                layer_cls_start=self.transition_layer_start,
                layer_cls_end=self.transition_layer_end,
            )
            return feature, layer_cls
        feature = self.backbone.forward_features_with_prompt(image, prompt_tokens)
        return feature, None

    def _build_transition_feature(
        self,
        texture_layers: Optional[torch.Tensor],
        structure_layers: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], Dict[str, torch.Tensor]]:
        if not self.use_transition_head:
            return None, {}

        features = {}
        transition_parts = []
        if texture_layers is not None and self.transition_texture_head is not None:
            texture_input = texture_layers.detach() if self.detach_transition_layers else texture_layers
            texture_transition = self.transition_texture_head(texture_input)
            features["feature_transition_texture"] = texture_transition
            transition_parts.append(texture_transition)
        if structure_layers is not None and self.transition_structure_head is not None:
            structure_input = structure_layers.detach() if self.detach_transition_layers else structure_layers
            structure_transition = self.transition_structure_head(structure_input)
            features["feature_transition_structure"] = structure_transition
            transition_parts.append(structure_transition)
        if not transition_parts:
            return None, features
        if len(transition_parts) == 2 and self.transition_fuser is not None:
            transition_feature = F.normalize(self.transition_fuser(torch.cat(transition_parts, dim=-1)), dim=-1)
        else:
            transition_feature = transition_parts[0]
        features["feature_transition"] = transition_feature
        return transition_feature, features

    def forward(self, batch: Dict[str, torch.Tensor], return_features: bool = True) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Batch keys:
            image: normalized Tensor [B, 3, 224, 224].
            image_raw: raw Tensor [B, 3, 224, 224], optional but preferred.
        """

        image = batch["image"]
        image_raw = batch.get("image_raw", image)
        batch_size = image.shape[0]

        if self.disable_structural_prior:
            prior_map, prior_vec, prior_stats = self._zero_prior(image_raw)
        else:
            prior_map, prior_vec, prior_stats = self.structural_prior(image_raw)
        if self.low_level_prior is not None:
            low_level_feature, low_level_stats = self.low_level_prior(image_raw)
        else:
            low_level_feature = None
            low_level_stats = None

        texture_prompt, structure_prompt = self.dual_prompt(
            batch_size,
            prior_vec,
            disable_modulation=self.disable_prompt_modulation or self.disable_structural_prior,
        )

        zero_feature = image.new_zeros(batch_size, self.proj_dim)
        local_features = {}
        texture_layers = None
        structure_layers = None

        if self.structure_only:
            f_structure, structure_layers = self._forward_prompt_branch(image, structure_prompt)
            z_structure = self.structure_proj(f_structure)
            z_texture = zero_feature
            fused_feature = z_structure
            gate_weights = image.new_tensor([[0.0, 1.0]]).expand(batch_size, -1)
        elif self.texture_only:
            f_texture, texture_layers = self._forward_prompt_branch(image, texture_prompt)
            z_texture = self.texture_proj(f_texture)
            z_structure = zero_feature
            fused_feature = z_texture
            gate_weights = image.new_tensor([[1.0, 0.0]]).expand(batch_size, -1)
        else:
            f_texture, texture_layers = self._forward_prompt_branch(image, texture_prompt)
            f_structure, structure_layers = self._forward_prompt_branch(image, structure_prompt)
            z_texture = self.texture_proj(f_texture)
            z_structure = self.structure_proj(f_structure)
            fused_feature, gate_weights = self.routing_gate(
                z_texture,
                z_structure,
                prior_vec,
                prior_stats,
                extra_stats=low_level_stats if self.low_level_stats_to_gate else None,
            )

        if self.use_external_transition_backbone:
            texture_layers = self._forward_external_transition_layers(image)
            structure_layers = None
        transition_feature, transition_features = self._build_transition_feature(texture_layers, structure_layers)

        if self.low_level_fuser is not None and low_level_feature is not None:
            low_level_delta = self.low_level_fuser(torch.cat([fused_feature, low_level_feature], dim=-1))
            fused_feature = F.normalize(fused_feature + low_level_delta, dim=-1)

        logits = self.classifier_fused(fused_feature)
        logits_texture = self.classifier_texture(z_texture)
        logits_structure = self.classifier_structure(z_structure)
        logits_transition = (
            self.classifier_transition(transition_feature)
            if self.classifier_transition is not None and transition_feature is not None
            else None
        )
        logits_low_level = self.classifier_low_level(low_level_feature) if self.classifier_low_level is not None else None

        outputs = {
            "logits": logits,
            "logits_texture": logits_texture,
            "logits_structure": logits_structure,
            "feature": fused_feature,
            "feature_texture": z_texture,
            "feature_structure": z_structure,
            "prior_map": prior_map,
            "prior_vec": prior_vec,
            "prior_stats": prior_stats,
            "gate_weights": gate_weights,
        }
        if logits_transition is not None:
            outputs["logits_transition"] = logits_transition
        if logits_low_level is not None and low_level_feature is not None and low_level_stats is not None:
            outputs["logits_low_level"] = logits_low_level
            outputs["feature_low_level"] = low_level_feature
            outputs["low_level_stats"] = low_level_stats
        outputs.update(transition_features)
        return outputs



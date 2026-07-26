"""Promptable ViT wrapper based on timm VisionTransformer models."""

from __future__ import annotations

from typing import Optional, Tuple
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
except ImportError:  # pragma: no cover - handled with a clear runtime error.
    timm = None


class PromptableViT(nn.Module):
    """A timm ViT with prompt injection after the CLS token.

    Prompt insertion:
        [CLS] + prompt_tokens + patch_tokens

    Args:
        model_name: timm model name.
        pretrained: Load pretrained weights when available.
        freeze_backbone: Freeze patch embedding and transformer blocks.
        unfreeze_last_k_blocks: Re-enable gradients for the last K blocks.
        max_prompt_tokens: Capacity for learnable prompt positional embeddings.
    """

    def __init__(
        self,
        model_name: str = "vit_base_patch16_224",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        unfreeze_last_k_blocks: int = 0,
        max_prompt_tokens: int = 64,
        openai_clip_checkpoint: str = "",
    ):
        super().__init__()
        if timm is None:
            raise RuntimeError("timm is required. Install project dependencies with `pip install -r requirements.txt`.")

        try:
            self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        except Exception:
            if not pretrained:
                raise
            self.model = timm.create_model(model_name, pretrained=False, num_classes=0)
        embed_dim = getattr(self.model, "embed_dim", None)
        if embed_dim is None:
            embed_dim = getattr(self.model, "num_features")
        self.embed_dim = int(embed_dim)
        self.max_prompt_tokens = max_prompt_tokens
        self.prompt_pos_embed = nn.Parameter(torch.zeros(1, max_prompt_tokens, self.embed_dim))
        nn.init.trunc_normal_(self.prompt_pos_embed, std=0.02)
        if openai_clip_checkpoint:
            self._load_openai_clip_visual(openai_clip_checkpoint)
        self._set_backbone_trainability(freeze_backbone, unfreeze_last_k_blocks)

    def _load_openai_clip_visual(self, checkpoint_path: str) -> None:
        """Load local OpenAI CLIP ViT visual weights into a timm CLIP-style ViT."""

        path = Path(checkpoint_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"OpenAI CLIP checkpoint not found: {path}")
        try:
            source = torch.jit.load(str(path), map_location="cpu").state_dict()
        except RuntimeError:
            source = torch.load(path, map_location="cpu")
            if isinstance(source, dict) and "state_dict" in source:
                source = source["state_dict"]

        target = self.model.state_dict()
        mapped = {}

        def add(target_key: str, source_key: str, value=None) -> None:
            if target_key not in target:
                return
            if value is None and source_key not in source:
                return
            tensor = source[source_key] if value is None else value
            tensor = tensor.detach().to(dtype=target[target_key].dtype)
            if tuple(tensor.shape) == tuple(target[target_key].shape):
                mapped[target_key] = tensor

        if "visual.class_embedding" in source:
            add("cls_token", "visual.class_embedding", source["visual.class_embedding"].view(1, 1, -1))
        if "visual.positional_embedding" in source:
            pos = source["visual.positional_embedding"]
            add("pos_embed", "visual.positional_embedding", pos.view(1, -1, pos.shape[-1]))
        if "visual.conv1.weight" in source:
            add("patch_embed.proj.weight", "visual.conv1.weight")
            if "patch_embed.proj.bias" in target:
                mapped["patch_embed.proj.bias"] = torch.zeros_like(target["patch_embed.proj.bias"])
        add("norm_pre.weight", "visual.ln_pre.weight")
        add("norm_pre.bias", "visual.ln_pre.bias")
        add("norm.weight", "visual.ln_post.weight")
        add("norm.bias", "visual.ln_post.bias")

        num_blocks = len(getattr(self.model, "blocks", []))
        for idx in range(num_blocks):
            src = f"visual.transformer.resblocks.{idx}"
            dst = f"blocks.{idx}"
            add(f"{dst}.norm1.weight", f"{src}.ln_1.weight")
            add(f"{dst}.norm1.bias", f"{src}.ln_1.bias")
            add(f"{dst}.attn.qkv.weight", f"{src}.attn.in_proj_weight")
            add(f"{dst}.attn.qkv.bias", f"{src}.attn.in_proj_bias")
            add(f"{dst}.attn.proj.weight", f"{src}.attn.out_proj.weight")
            add(f"{dst}.attn.proj.bias", f"{src}.attn.out_proj.bias")
            add(f"{dst}.norm2.weight", f"{src}.ln_2.weight")
            add(f"{dst}.norm2.bias", f"{src}.ln_2.bias")
            add(f"{dst}.mlp.fc1.weight", f"{src}.mlp.c_fc.weight")
            add(f"{dst}.mlp.fc1.bias", f"{src}.mlp.c_fc.bias")
            add(f"{dst}.mlp.fc2.weight", f"{src}.mlp.c_proj.weight")
            add(f"{dst}.mlp.fc2.bias", f"{src}.mlp.c_proj.bias")

        self.model.load_state_dict(mapped, strict=False)
        print(f"Loaded OpenAI CLIP visual weights from {path}: {len(mapped)} tensors")
    def _set_backbone_trainability(self, freeze_backbone: bool, unfreeze_last_k_blocks: int) -> None:
        if not freeze_backbone:
            return
        for param in self.model.parameters():
            param.requires_grad = False
        if unfreeze_last_k_blocks > 0 and hasattr(self.model, "blocks"):
            for block in self.model.blocks[-unfreeze_last_k_blocks:]:
                for param in block.parameters():
                    param.requires_grad = True
        for module_name in ["norm", "fc_norm"]:
            module = getattr(self.model, module_name, None)
            if module is not None:
                for param in module.parameters():
                    param.requires_grad = True

    def _resize_patch_pos_embed(self, patch_pos: torch.Tensor, num_patches: int) -> torch.Tensor:
        """Interpolate absolute patch position embeddings if image size changes."""

        if patch_pos.shape[1] == num_patches:
            return patch_pos
        old_size = int(patch_pos.shape[1] ** 0.5)
        new_size = int(num_patches ** 0.5)
        if old_size * old_size != patch_pos.shape[1] or new_size * new_size != num_patches:
            raise ValueError(
                f"Cannot resize positional embedding from {patch_pos.shape[1]} to {num_patches} patches."
            )
        patch_pos = patch_pos.reshape(1, old_size, old_size, -1).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos, size=(new_size, new_size), mode="bicubic", align_corners=False)
        return patch_pos.permute(0, 2, 3, 1).reshape(1, num_patches, -1)

    def _tokens_with_position(self, patch_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return CLS and patch tokens with original ViT positional embeddings."""

        batch_size, num_patches, _ = patch_tokens.shape
        cls_token = getattr(self.model, "cls_token", None)
        if cls_token is None:
            cls_tokens = patch_tokens.new_zeros(batch_size, 1, patch_tokens.shape[-1])
            cls_pos = patch_tokens.new_zeros(1, 1, patch_tokens.shape[-1])
            patch_pos = getattr(self.model, "pos_embed", patch_tokens.new_zeros(1, num_patches, patch_tokens.shape[-1]))
        else:
            cls_tokens = cls_token.expand(batch_size, -1, -1)
            pos_embed = getattr(self.model, "pos_embed", None)
            if pos_embed is None:
                cls_pos = patch_tokens.new_zeros(1, 1, patch_tokens.shape[-1])
                patch_pos = patch_tokens.new_zeros(1, num_patches, patch_tokens.shape[-1])
            elif pos_embed.shape[1] == num_patches + 1:
                cls_pos = pos_embed[:, :1]
                patch_pos = pos_embed[:, 1:]
            elif pos_embed.shape[1] == num_patches:
                cls_pos = patch_tokens.new_zeros(1, 1, patch_tokens.shape[-1])
                patch_pos = pos_embed
            else:
                cls_pos = pos_embed[:, :1]
                patch_pos = pos_embed[:, 1:]
        patch_pos = self._resize_patch_pos_embed(patch_pos, num_patches)
        return cls_tokens + cls_pos, patch_tokens + patch_pos

    def forward_features_with_prompt(
        self,
        x: torch.Tensor,
        prompt_tokens: torch.Tensor,
        return_tokens: bool = False,
        return_layer_cls: bool = False,
        layer_cls_count: int = 4,
        layer_cls_start: Optional[int] = None,
        layer_cls_end: Optional[int] = None,
    ):
        """Run ViT with prompt tokens.

        Args:
            x: Tensor [B, 3, H, W].
            prompt_tokens: Tensor [B, P, D].
            return_tokens: Also return full token sequence [B, 1 + P + N, D].
            return_layer_cls: Also return selected block-level CLS features [B, K, D].
            layer_cls_count: Number of final transformer blocks used when no explicit range is given.
            layer_cls_start: Optional first transformer block index for layer-level CLS features.
            layer_cls_end: Optional exclusive end transformer block index for layer-level CLS features.
        """

        if prompt_tokens.shape[1] > self.max_prompt_tokens:
            raise ValueError(
                f"Got {prompt_tokens.shape[1]} prompt tokens, but max_prompt_tokens={self.max_prompt_tokens}."
            )

        patch_tokens = self.model.patch_embed(x)  # [B, N, D]
        cls_tokens, patch_tokens = self._tokens_with_position(patch_tokens)
        prompt_pos = self.prompt_pos_embed[:, : prompt_tokens.shape[1]].to(dtype=prompt_tokens.dtype)
        prompt_tokens = prompt_tokens + prompt_pos
        tokens = torch.cat([cls_tokens, prompt_tokens, patch_tokens], dim=1)

        pos_drop = getattr(self.model, "pos_drop", None)
        if pos_drop is not None:
            tokens = pos_drop(tokens)
        norm_pre = getattr(self.model, "norm_pre", None)
        if norm_pre is not None:
            tokens = norm_pre(tokens)

        layer_cls = []
        blocks = list(self.model.blocks)
        layer_cls_count = max(1, int(layer_cls_count))
        if return_layer_cls and layer_cls_start is not None:
            layer_start = max(0, int(layer_cls_start))
            layer_end = len(blocks) if layer_cls_end is None else min(len(blocks), int(layer_cls_end))
            if layer_end <= layer_start:
                layer_end = min(len(blocks), layer_start + layer_cls_count)
        else:
            layer_end = len(blocks)
            layer_start = max(0, layer_end - layer_cls_count)
        for block_index, block in enumerate(blocks):
            tokens = block(tokens)
            if return_layer_cls and layer_start <= block_index < layer_end:
                layer_cls.append(tokens[:, 0])
        norm = getattr(self.model, "norm", None)
        if norm is not None:
            tokens = norm(tokens)
        feature = tokens[:, 0]  # CLS feature [B, D]

        if return_layer_cls:
            if layer_cls:
                layer_cls_tensor = torch.stack(layer_cls, dim=1)
                if norm is not None:
                    layer_cls_tensor = norm(layer_cls_tensor)
            else:
                layer_cls_tensor = feature.unsqueeze(1)
            if return_tokens:
                return feature, tokens, layer_cls_tensor
            return feature, layer_cls_tensor
        if return_tokens:
            return feature, tokens
        return feature

    def forward(self, x: torch.Tensor, prompt_tokens: Optional[torch.Tensor] = None):
        if prompt_tokens is None:
            prompt_tokens = x.new_zeros(x.shape[0], 0, self.embed_dim)
        return self.forward_features_with_prompt(x, prompt_tokens)



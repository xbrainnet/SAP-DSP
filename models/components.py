"""Core neural building blocks for SAP-DSP."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    """MLP projection head with L2-normalized output."""

    def __init__(self, in_dim: int, hidden_dim: int = 512, out_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class StructuralArtifactPrior(nn.Module):
    """Extract explicit structure evidence from images.

    Input:
        x: Tensor [B, 3, H, W], raw [0, 1] or ImageNet normalized.

    Returns:
        prior_map: Tensor [B, 1, H, W]
        prior_vec: Tensor [B, out_dim]
        prior_stats: Tensor [B, 8]
    """

    def __init__(self, out_dim: int = 256, eps: float = 1e-6):
        super().__init__()
        self.out_dim = out_dim
        self.eps = eps

        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]])
        laplacian = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
        h_line = torch.tensor([[-1.0, -1.0, -1.0], [2.0, 2.0, 2.0], [-1.0, -1.0, -1.0]])
        v_line = h_line.t().contiguous()

        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))
        self.register_buffer("laplacian_kernel", laplacian.view(1, 1, 3, 3))
        self.register_buffer("h_line_kernel", h_line.view(1, 1, 3, 3))
        self.register_buffer("v_line_kernel", v_line.view(1, 1, 3, 3))
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.prior_head = nn.Sequential(
            nn.Conv2d(5, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.stats_mlp = nn.Sequential(
            nn.Linear(8, out_dim),
            nn.GELU(),
            nn.LayerNorm(out_dim),
            nn.Linear(out_dim, out_dim),
        )

    def _to_zero_one(self, x: torch.Tensor) -> torch.Tensor:
        if x.detach().min() < -0.05 or x.detach().max() > 1.05:
            x = x * self.imagenet_std.to(dtype=x.dtype) + self.imagenet_mean.to(dtype=x.dtype)
        return x.clamp(0.0, 1.0)

    def _normalize_map(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.flatten(1)
        min_val = flat.min(dim=1).values.view(-1, 1, 1, 1)
        max_val = flat.max(dim=1).values.view(-1, 1, 1, 1)
        return (x - min_val) / (max_val - min_val + self.eps)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self._to_zero_one(x)
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        gray = 0.299 * r + 0.587 * g + 0.114 * b

        grad_x = F.conv2d(gray, self.sobel_x.to(dtype=x.dtype), padding=1)
        grad_y = F.conv2d(gray, self.sobel_y.to(dtype=x.dtype), padding=1)
        edge_map = self._normalize_map(torch.sqrt(grad_x.square() + grad_y.square() + self.eps))

        lap_map = self._normalize_map(torch.abs(F.conv2d(gray, self.laplacian_kernel.to(dtype=x.dtype), padding=1)))
        h_line_map = self._normalize_map(torch.abs(F.conv2d(gray, self.h_line_kernel.to(dtype=x.dtype), padding=1)))
        v_line_map = self._normalize_map(torch.abs(F.conv2d(gray, self.v_line_kernel.to(dtype=x.dtype), padding=1)))

        local_mean = F.avg_pool2d(edge_map, kernel_size=7, stride=1, padding=3)
        local_second = F.avg_pool2d(edge_map.square(), kernel_size=7, stride=1, padding=3)
        local_var_map = self._normalize_map((local_second - local_mean.square()).clamp_min(0.0))

        prior_input = torch.cat([edge_map, lap_map, h_line_map, v_line_map, local_var_map], dim=1)
        prior_map = self.prior_head(prior_input)

        def spatial_mean(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.flatten(1).mean(dim=1)

        prior_stats = torch.stack(
            [
                spatial_mean(edge_map),
                spatial_mean(lap_map),
                spatial_mean(h_line_map),
                spatial_mean(v_line_map),
                spatial_mean(local_var_map),
                spatial_mean(prior_map),
                prior_map.flatten(1).std(dim=1, unbiased=False),
                prior_map.flatten(1).max(dim=1).values,
            ],
            dim=1,
        )
        prior_vec = self.stats_mlp(prior_stats)
        return prior_map, prior_vec, prior_stats


class LowLevelStatsEncoder(nn.Module):
    """Encode handcrafted-inspired image statistics as a compact prior.

    The statistics intentionally avoid file-level cues such as original size or
    file format. They are computed from the transformed RGB tensor so the branch
    focuses on color, contrast, edge, blur, and high-frequency evidence.
    """

    stats_dim = 40

    def __init__(self, out_dim: int = 512, hidden_dim: int = 256, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]])
        laplacian = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))
        self.register_buffer("laplacian_kernel", laplacian.view(1, 1, 3, 3))
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer("quantiles", torch.tensor([0.05, 0.50, 0.95]))

        self.encoder = nn.Sequential(
            nn.LayerNorm(self.stats_dim),
            nn.Linear(self.stats_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_dim, out_dim),
        )

    def _to_zero_one(self, x: torch.Tensor) -> torch.Tensor:
        if x.detach().min() < -0.05 or x.detach().max() > 1.05:
            x = x * self.imagenet_std.to(dtype=x.dtype) + self.imagenet_mean.to(dtype=x.dtype)
        return x.clamp(0.0, 1.0)

    def _channel_stats(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.flatten(2)
        q = torch.quantile(flat.float(), self.quantiles.to(device=x.device), dim=2).to(dtype=x.dtype)
        q05, q50, q95 = q[0], q[1], q[2]
        return torch.cat(
            [
                flat.mean(dim=2),
                flat.std(dim=2, unbiased=False),
                q05,
                q50,
                q95,
            ],
            dim=1,
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self._to_zero_one(x)
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        gray = 0.299 * r + 0.587 * g + 0.114 * b
        max_rgb = x.max(dim=1, keepdim=True).values
        min_rgb = x.min(dim=1, keepdim=True).values
        saturation = (max_rgb - min_rgb) / (max_rgb + self.eps)

        grad_x = F.conv2d(gray, self.sobel_x.to(dtype=x.dtype), padding=1)
        grad_y = F.conv2d(gray, self.sobel_y.to(dtype=x.dtype), padding=1)
        grad = torch.sqrt(grad_x.square() + grad_y.square() + self.eps)
        lap = torch.abs(F.conv2d(gray, self.laplacian_kernel.to(dtype=x.dtype), padding=1))
        high_freq = torch.abs(gray - F.avg_pool2d(gray, kernel_size=5, stride=1, padding=2))

        stats = torch.cat(
            [
                self._channel_stats(x),
                self._channel_stats(gray),
                self._channel_stats(saturation),
                self._channel_stats(max_rgb),
                self._channel_stats(grad)[:, [0, 1, 4]],
                self._channel_stats(lap)[:, [0, 1, 4]],
                lap.flatten(1).var(dim=1, unbiased=False).unsqueeze(1),
                self._channel_stats(high_freq)[:, [0, 1, 4]],
            ],
            dim=1,
        )
        feature = F.normalize(self.encoder(stats), dim=-1)
        return feature, stats


class DualManifoldPrompt(nn.Module):
    """Generate texture prompts and prior-modulated structure prompts."""

    def __init__(
        self,
        prompt_dim: int,
        num_texture_tokens: int = 8,
        num_structure_tokens: int = 8,
        prior_dim: int = 256,
        prompt_init_std: float = 0.02,
        disable_prior_modulation: bool = False,
    ):
        super().__init__()
        self.prompt_dim = prompt_dim
        self.num_texture_tokens = num_texture_tokens
        self.num_structure_tokens = num_structure_tokens
        self.disable_prior_modulation = disable_prior_modulation

        self.texture_prompt = nn.Parameter(torch.empty(num_texture_tokens, prompt_dim))
        self.structure_prompt = nn.Parameter(torch.empty(num_structure_tokens, prompt_dim))
        nn.init.normal_(self.texture_prompt, std=prompt_init_std)
        nn.init.normal_(self.structure_prompt, std=prompt_init_std)

        self.prior_to_film = nn.Sequential(
            nn.Linear(prior_dim, prior_dim),
            nn.GELU(),
            nn.LayerNorm(prior_dim),
            nn.Linear(prior_dim, 2 * num_structure_tokens * prompt_dim),
        )
        nn.init.zeros_(self.prior_to_film[-1].weight)
        nn.init.zeros_(self.prior_to_film[-1].bias)

    def forward(
        self,
        batch_size: int,
        prior_vec: Optional[torch.Tensor],
        disable_modulation: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        texture_prompt = self.texture_prompt.unsqueeze(0).expand(batch_size, -1, -1)
        structure_prompt = self.structure_prompt.unsqueeze(0).expand(batch_size, -1, -1)
        disabled = self.disable_prior_modulation if disable_modulation is None else disable_modulation
        if disabled or prior_vec is None:
            return texture_prompt, structure_prompt

        gamma, beta = self.prior_to_film(prior_vec).chunk(2, dim=-1)
        gamma = gamma.view(batch_size, self.num_structure_tokens, self.prompt_dim)
        beta = beta.view(batch_size, self.num_structure_tokens, self.prompt_dim)
        return texture_prompt, structure_prompt * (1.0 + gamma) + beta


class StructureAwareRoutingGate(nn.Module):
    """Fuse texture and structure features with learned or fixed weights."""

    def __init__(
        self,
        feature_dim: int,
        prior_dim: int,
        num_stats: int = 8,
        extra_stats_dim: int = 0,
        hidden_dim: int = 256,
        disable_routing_gate: bool = False,
    ):
        super().__init__()
        self.disable_routing_gate = disable_routing_gate
        self.gate = nn.Sequential(
            nn.Linear(2 * feature_dim + prior_dim + num_stats + extra_stats_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 2),
        )

    def forward(
        self,
        z_texture: torch.Tensor,
        z_structure: torch.Tensor,
        prior_vec: torch.Tensor,
        prior_stats: torch.Tensor,
        extra_stats: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.disable_routing_gate:
            gate_weights = z_texture.new_full((z_texture.shape[0], 2), 0.5)
        else:
            gate_parts = [z_texture, z_structure, prior_vec, prior_stats]
            if extra_stats is not None:
                gate_parts.append(extra_stats)
            gate_input = torch.cat(gate_parts, dim=-1)
            gate_weights = torch.softmax(self.gate(gate_input), dim=-1)
        fused_feature = F.normalize(
            gate_weights[:, 0:1] * z_texture + gate_weights[:, 1:2] * z_structure,
            dim=-1,
        )
        return fused_feature, gate_weights


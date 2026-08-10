"""TurtleBot mNTFields metric network used by the workspace backend.

This is the architecture from ``mntfields_tb`` rather than the smaller
factorized AntFields network used by the C-space backend.  The network emits
the travel-time metric directly and intentionally has no auxiliary geometry
or unsafe-classification head.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn import InstanceNorm1d, Linear


class NN(torch.nn.Module):
    ARCHITECTURE_VERSION = "mntfields_tb_direct_metric_v1"

    def __init__(self, device: str, dim: int, B: Tensor):
        super().__init__()
        self._inference_weight_cache: dict[int, Tensor] = {}
        self.dim = int(dim)
        self.hidden_dim = 256
        self.B = B.T.to(device)
        self._fourier_w = 2.0 * math.pi * self.B
        self.softplus = torch.nn.Softplus(beta=10.0)
        self.block_count = 2

        fourier_dim = 2 * self.B.shape[1]
        self.encoder = torch.nn.ModuleList([Linear(fourier_dim, self.hidden_dim)])
        self.encoder.extend(
            Linear(self.hidden_dim, self.hidden_dim)
            for _ in range(3 * self.block_count)
        )
        self.encoder.append(Linear(self.hidden_dim, self.hidden_dim))
        self.encoder_norm = InstanceNorm1d(self.hidden_dim)
        self.gate = torch.nn.ModuleList(Linear(1, 1) for _ in range(self.block_count))
        self.pe_gate = torch.nn.ModuleList(
            Linear(self.hidden_dim, self.hidden_dim) for _ in range(2)
        )

    def init_weights(self, module: torch.nn.Module) -> None:
        if isinstance(module, Linear):
            stdv = np.sqrt(2.0 / (module.weight.size(0) + module.weight.size(1)))
            torch.nn.init.trunc_normal_(
                module.weight,
                mean=0.0,
                std=stdv,
                a=-2.0 * stdv,
                b=2.0 * stdv,
            )
            module.bias.data.zero_()
        for gate in self.gate:
            gate.weight.data.zero_()
            gate.bias.data.zero_()

    def input_mapping(self, x: Tensor) -> Tensor:
        projected = x @ self._fourier_w
        return torch.cat((torch.sin(projected), torch.cos(projected)), dim=-1)

    def lip_norm(self, weight: Tensor) -> Tensor:
        row_norm = torch.sqrt(torch.sum(weight**2, dim=1)).detach().clamp_min(1.0e-8)
        scale = 1.0 + 1.0e-5 - self.softplus(1.0 - 1.0 / row_norm)
        return weight * scale.unsqueeze(1)

    def _linear(self, x: Tensor, layer: Linear) -> Tensor:
        weight = self._inference_weight_cache.get(id(layer))
        if weight is None or self.training:
            weight = self.lip_norm(layer.weight)
        return x @ weight.T + layer.bias

    def prepare_inference_cache(self) -> None:
        """Cache frozen Lipschitz-normalized weights used by field queries."""
        if self.training:
            return
        with torch.no_grad():
            self._inference_weight_cache = {
                id(layer): self.lip_norm(layer.weight).detach()
                for layer in list(self.encoder) + list(self.pe_gate)
            }

    def train(self, mode: bool = True):
        result = super().train(mode)
        if mode:
            # Optimizer updates invalidate every cached transformed weight.
            self._inference_weight_cache.clear()
        elif not self._inference_weight_cache:
            self.prepare_inference_cache()
        return result

    def out(self, coords: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        coords = coords.clone().detach().requires_grad_(True)
        if coords.ndim != 2 or coords.shape[1] != 2 * self.dim:
            raise ValueError(
                f"Expected pair coordinates [N,{2 * self.dim}], got {tuple(coords.shape)}"
            )
        size = coords.shape[0]
        x = torch.vstack((coords[:, : self.dim], coords[:, self.dim :]))
        x = self.input_mapping(x)

        u = torch.sin(self._linear(x, self.pe_gate[0]))
        v = torch.sin(self._linear(x, self.pe_gate[1]))
        for block in range(self.block_count):
            residual = x
            for offset in range(2):
                y = self._linear(x, self.encoder[3 * block + 1 + offset])
                sine = torch.sin(y)
                x = u * sine + v * (1.0 - sine)
            y = self._linear(x, self.encoder[3 * block + 3])
            blend = torch.sigmoid(0.1 * self.gate[block].weight)
            x = (1.0 - blend) * residual + blend * torch.sin(y)

        y = self._linear(x, self.encoder[-1])
        # Keep the reference's two-dimensional InstanceNorm operation. In
        # this form every encoded endpoint is normalized independently across
        # its latent features, so a query is not affected by other pairs in
        # the inference batch.
        y = F.instance_norm(
            y.unsqueeze(0),
            running_mean=None,
            running_var=None,
            weight=None,
            bias=None,
            use_input_stats=True,
            momentum=0.1,
            eps=self.encoder_norm.eps,
        ).squeeze(0)
        x0, x1 = y[:size], y[size:]
        metric_feature = torch.sqrt(torch.square(x0 - x1) + 1.0e-6)
        metric_feature = metric_feature.view(size, -1, 16)
        pooled = (
            torch.logsumexp(10.0 * metric_feature, dim=2) - math.log(16.0)
        ) / 10.0
        travel_time = 0.2 * torch.sum(pooled, dim=1, keepdim=True)
        return travel_time, self.encoder[-1].weight, coords

    def forward(self, coords: Tensor) -> tuple[Tensor, Tensor]:
        output, _weight, mapped = self.out(coords)
        return output, mapped

"""Lightweight simulated int8 QAT (STE fake quantization) for SMALL edge CNNs.

Activations: per-tensor symmetric int8.
Weights: per-output-channel symmetric int8 (matches TFLite Micro int8 convention).
BatchNorm is folded analytically at eval time by PyTorch; fake quant stays active
in both train and eval so the reported metric reflects the quantized forward pass.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _FakeQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return torch.clamp(torch.round(x / scale), -127.0, 127.0) * scale

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


def fake_quant_int8(x: torch.Tensor, per_channel: bool = False) -> torch.Tensor:
    if per_channel and x.ndim >= 2:
        dims = tuple(range(1, x.ndim))
        scale = x.abs().amax(dim=dims, keepdim=True).clamp(min=1e-8) / 127.0
    else:
        scale = x.abs().amax().clamp(min=1e-8) / 127.0
    return _FakeQuantSTE.apply(x, scale)


class QConv2d(nn.Module):
    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        self.conv = conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = fake_quant_int8(x, per_channel=False)
        w = fake_quant_int8(self.conv.weight, per_channel=True)
        return F.conv2d(x, w, self.conv.bias, self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups)


class QLinear(nn.Module):
    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.linear = linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = fake_quant_int8(x, per_channel=False)
        w = fake_quant_int8(self.linear.weight, per_channel=True)
        return F.linear(x, w, self.linear.bias)


def _set_submodule(root: nn.Module, name: str, module: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], module)


def enable_qat(model: nn.Module) -> nn.Module:
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Conv2d):
            _set_submodule(model, name, QConv2d(mod))
        elif isinstance(mod, nn.Linear):
            _set_submodule(model, name, QLinear(mod))
    return model

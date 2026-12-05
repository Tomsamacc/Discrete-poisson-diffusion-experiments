"""Adapter, moment maps, and the two matched backbones."""

import importlib.util
import math
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from mpdm_kernel.spec import GMIN, PRIOR_MEAN, REPO, UNET_FILE

_mlp_spec = importlib.util.spec_from_file_location("itdpdm_1d_mlp", REPO / "model" / "1d_mlp.py")
_mlp = importlib.util.module_from_spec(_mlp_spec)
_mlp_spec.loader.exec_module(_mlp)
ConditionalLayer = _mlp.ConditionalLayer
timestep_embedding = _mlp.timestep_embedding


def adapt(raw_count, gamma, adapter, gmin=GMIN):
    """Normalize once. raw_count is the integer state and gamma is the physical exposure."""
    gamma = torch.as_tensor(gamma, dtype=torch.float32, device=raw_count.device)
    if gamma.ndim == 0 or gamma.numel() == 1:
        gamma = gamma.reshape(()).expand(raw_count.shape[0])
    gamma = gamma.reshape(raw_count.shape[0])
    view = gamma.reshape(-1, *([1] * (raw_count.ndim - 1)))
    raw = raw_count.float()
    if adapter == "A":
        scale = view.clamp_min(float(gmin))
        return raw / scale, scale.reshape(-1).log()
    if adapter == "B":
        scale = 1.0 + view
        return raw / scale, (1.0 / scale).reshape(-1)
    raise KeyError(adapter)


def inv_softplus(value):
    value = np.asarray(value, dtype=np.float64)
    return np.log(np.expm1(value))


def unbounded_moments(head1, head2, head3, floor=1e-8):
    """Positive Gamma moments. A vanished mean is reported, not replaced in one denominator."""
    del floor
    first = torch.nn.functional.softplus(head1.double())
    second = first.square() + torch.nn.functional.softplus(head2.double())
    positive = first > 0
    third = torch.full_like(first, float("inf"))
    third = torch.where(positive, second.square() / first + torch.nn.functional.softplus(head3.double()), third)
    return {"m1": first, "m2": second, "m3": third, "floor_hit": ~positive}


def bounded_moments(head1, head2, head3, edge=1e-6):
    """Feasible raw moments for a coordinate in [0, 1]."""
    first = torch.sigmoid(head1.double())
    zero = first <= float(edge)
    one = first >= 1.0 - float(edge)
    interior = ~(zero | one)
    safe = first.clamp(float(edge), 1.0 - float(edge))
    root2 = safe + (safe.sqrt() - safe) * torch.sigmoid(head2.double())
    second = root2.square()
    lower = second.square() / safe
    upper = second - (safe - second).square() / (1.0 - safe)
    upper = torch.maximum(upper, lower)
    span = upper.clamp_min(0).pow(1.0 / 3.0) - lower.clamp_min(0).pow(1.0 / 3.0)
    root3 = lower.clamp_min(0).pow(1.0 / 3.0) + span * torch.sigmoid(head3.double())
    third = root3.pow(3)
    second = torch.where(zero, torch.zeros_like(second), second)
    third = torch.where(zero, torch.zeros_like(third), third)
    second = torch.where(one, torch.ones_like(second), second)
    third = torch.where(one, torch.ones_like(third), third)
    return {
        "m1": torch.where(one, torch.ones_like(first), torch.where(zero, torch.zeros_like(first), first)),
        "m2": second,
        "m3": third,
        "boundary": ~interior,
    }


class ToyMoments(nn.Module):
    def __init__(self):
        super().__init__()
        hidden = 128
        width = 4 * hidden
        self.gmin = float(GMIN)
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden, width),
            nn.LeakyReLU(0.02),
            nn.Linear(width, width),
        )
        self.in_fc = nn.Linear(2, hidden)
        self.layers = nn.ModuleList(ConditionalLayer(hidden, hidden, width) for _ in range(3))
        self.act = nn.LeakyReLU(0.02)
        self.heads = nn.ModuleList(nn.Linear(hidden, 2) for _ in range(3))
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        bias = inv_softplus(np.asarray(PRIOR_MEAN, dtype=np.float64))
        self.heads[0].bias.data.copy_(torch.tensor(bias, dtype=self.heads[0].bias.dtype))

    def features(self, image_feature, time_feature):
        embedding = self.time_mlp(timestep_embedding(time_feature.reshape(-1), 128))
        hidden = self.in_fc(image_feature)
        for layer in self.layers:
            hidden = layer(hidden, embedding)
        return self.act(hidden)

    def moments(self, raw_count, gamma, adapter, feature=None):
        if feature is None:
            image_feature, time_feature = adapt(raw_count, gamma, adapter, self.gmin)
            feature = self.features(image_feature, time_feature)
        heads = [head(feature) for head in self.heads]
        mapped = unbounded_moments(*heads)
        mapped["feature"] = feature
        return mapped


def _unet():
    root = Path("/home/tomsama/scratch/itdpdm/refs/ITdiffusion")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    if "diffusers" not in sys.modules:
        module = types.ModuleType("diffusers")

        class _Unused(nn.Module):
            pass

        module.UNet2DModel = _Unused
        sys.modules["diffusers"] = module
    from utilsitd.unet import UNetModel

    return UNetModel


class ImageMoments(nn.Module):
    def __init__(self, train_mean, use_checkpoint=True):
        super().__init__()
        self.gmin = float(GMIN)
        self.unet_file = str(UNET_FILE)
        backbone = _unet()
        self.backbone = backbone(
            in_channels=1,
            model_channels=128,
            out_channels=128,
            num_res_blocks=3,
            attention_resolutions=(16,),
            dropout=0.3,
            channel_mult=(1, 2, 2, 2, 2),
            conv_resample=True,
            dims=2,
            num_classes=None,
            use_checkpoint=bool(use_checkpoint),
            num_heads=4,
            use_scale_shift_norm=True,
        )
        conv = self.backbone.out[-1]
        nn.init.kaiming_uniform_(conv.weight, a=math.sqrt(5.0))
        if conv.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(conv.weight)
            bound = fan_in ** -0.5
            nn.init.uniform_(conv.bias, -bound, bound)
        self.heads = nn.ModuleList(nn.Conv2d(128, 1, kernel_size=3, padding=1) for _ in range(3))
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        probability = float(np.clip(train_mean, 1e-4, 1.0 - 1e-4))
        self.heads[0].bias.data.fill_(math.log(probability / (1.0 - probability)))

    def features(self, image_feature, time_feature):
        return self.backbone(image_feature, time_feature.reshape(-1))

    def moments(self, raw_count, gamma, adapter, feature=None):
        if feature is None:
            image_feature, time_feature = adapt(raw_count, gamma, adapter, self.gmin)
            feature = self.features(image_feature, time_feature)
        heads = [head(feature.float()) for head in self.heads]
        from reliability_v1.bounded_root import bounded_log_moments
        mapped = bounded_log_moments(*heads)
        mapped["feature"] = feature
        return mapped


def parameter_report(model):
    rows = []
    for name, parameter in model.named_parameters():
        rows.append({
            "name": name,
            "shape": list(parameter.shape),
            "numel": int(parameter.numel()),
            "requires_grad": bool(parameter.requires_grad),
        })
    heads = [int(sum(parameter.numel() for parameter in head.parameters())) for head in model.heads]
    backbone = int(sum(parameter.numel() for parameter in model.backbone.parameters())) if hasattr(model, "backbone") else int(
        sum(parameter.numel() for parameter in model.parameters()) - sum(heads)
    )
    return {
        "total": int(sum(parameter.numel() for parameter in model.parameters())),
        "trainable": int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)),
        "backbone_total": backbone,
        "head_total": heads,
        "parameters": rows,
    }

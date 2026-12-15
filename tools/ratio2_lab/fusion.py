"""Fusion operators for the opt-in lab; historical modules remain untouched."""

import torch
from torch import nn
from torch.nn import functional as F


def resize(feature, size):
    if feature.shape[-2:] == size:
        return feature
    return F.interpolate(feature, size=size, mode="bilinear", align_corners=False)


class Interaction(nn.Module):
    """A bounded low-dimensional interaction added before the original projection BN."""

    def __init__(self, rgb_channels, ir_channels, mode):
        super().__init__()
        if mode not in {"multiply", "add", "block0", "block50", "block100"}:
            raise ValueError(f"Unknown interaction: {mode}")
        self.mode = mode
        self.rgb = nn.Conv2d(rgb_channels, 8, 1, bias=False)
        self.ir = nn.Conv2d(ir_channels, 8, 1, bias=False)
        self.out = nn.Conv2d(8, rgb_channels, 1, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, rgb, ir):
        rgb, ir = self.rgb(rgb).tanh(), self.ir(ir).tanh()
        if self.mode.startswith("block"):
            batch, width, height, columns = ir.shape
            if rgb.shape[-2:] != (height * 2, columns * 2):
                raise ValueError("Block interaction needs a 2-by-2 RGB tile per IR cell.")
            tiles = rgb.reshape(batch, width, height, 2, columns, 2)
            center = int(self.mode.removeprefix("block")) / 100
            tiles = tiles - center * tiles.mean(dim=(3, 5), keepdim=True)
            mixed = (tiles * ir[:, :, :, None, :, None]).reshape_as(rgb)
        else:
            if rgb.shape != ir.shape:
                raise ValueError("Pointwise interaction needs equal native spatial grids.")
            mixed = rgb * ir if self.mode == "multiply" else (rgb + ir) * 0.5
        return self.out(mixed)


class StageGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.logits = nn.Conv2d(channels * 2, 1, kernel_size=3, padding=1)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)

    def forward(self, rgb, ir):
        return ir * (2 * self.logits(torch.cat((rgb, ir), dim=1)).sigmoid())


class StageMix(nn.Module):
    def __init__(self, channels, ir_channels, dynamic):
        super().__init__()
        self.project = nn.Conv2d(ir_channels, channels, 1, bias=False)
        self.selector = nn.Conv2d(3 * channels, 1, 1) if dynamic else None
        if self.selector is not None:
            nn.init.zeros_(self.selector.weight)
            nn.init.zeros_(self.selector.bias)

    def forward(self, rgb, shallow, deep):
        dtype = shallow.dtype
        compute_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        projected = self.project(deep)
        # Interpolation can promote one branch under AMP. Mix in a common dtype.
        with torch.autocast(device_type=shallow.device.type, enabled=False):
            deep = resize(projected.to(compute_dtype), shallow.shape[-2:])
            local = shallow.to(compute_dtype)
        alpha = 0.5
        if self.selector is not None:
            pair = torch.cat((rgb, shallow, deep.to(dtype)), dim=1)
            alpha = self.selector(pair).sigmoid().to(compute_dtype)
        with torch.autocast(device_type=shallow.device.type, enabled=False):
            mixed = torch.lerp(local, deep, alpha)
        return mixed.to(dtype)


def translate_grid(source, offset):
    """Sample at center+offset. Offset order is x/y in source grid cells."""
    dtype = source.dtype
    x = source.float() if dtype in (torch.float16, torch.bfloat16) else source
    height, width = x.shape[-2:]
    with torch.autocast(device_type=x.device.type, enabled=False):
        rows = (2 * torch.arange(height, device=x.device, dtype=x.dtype) + 1) / height - 1
        cols = (2 * torch.arange(width, device=x.device, dtype=x.dtype) + 1) / width - 1
        yy, xx = torch.meshgrid(rows, cols, indexing="ij")
        grid = torch.stack((xx, yy), -1)
        scale = grid.new_tensor((2 / width, 2 / height))
        delta = offset.to(x.dtype).permute(0, 2, 3, 1) * scale
        sampled = F.grid_sample(x, grid + delta, align_corners=False, padding_mode="border")
    return sampled.to(dtype)


class StageAlign(nn.Module):
    def __init__(self, channels, gated, limit=0.5):
        super().__init__()
        self.offset = nn.Conv2d(2 * channels, 2, 3, padding=1)
        self.gate = nn.Conv2d(3 * channels, 1, 3, padding=1) if gated else None
        self.limit = limit  # P4 stride 16, at most 8 RGB pixels per direction.
        for layer in (self.offset, self.gate):
            if layer is not None:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, rgb, ir):
        pair = torch.cat((rgb, ir), 1)
        dtype = ir.dtype
        original = ir.float() if dtype in (torch.float16, torch.bfloat16) else ir
        aligned = translate_grid(original, self.offset(pair).float().tanh() * self.limit)
        if self.gate is None:
            return aligned.to(dtype)
        correction = (aligned - original).to(dtype)
        alpha = self.gate(torch.cat((pair, correction), 1)).float().sigmoid().to(original.dtype)
        return torch.lerp(original, aligned, alpha).to(dtype)

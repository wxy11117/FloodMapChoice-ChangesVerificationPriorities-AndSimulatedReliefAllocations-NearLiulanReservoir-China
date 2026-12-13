"""Two-scale U-Net with independent modality encoders and masked fusion."""
import torch
from torch import nn
from torch.nn import functional as F


def block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1), nn.ReLU())


def sanitize(data, valid):
    if valid.dtype != torch.bool or valid.shape != data[:, :1].shape:
        raise ValueError("Expected boolean validity mask of shape [N,1,H,W]")
    valid = valid & torch.isfinite(data).all(dim=1, keepdim=True)
    return torch.where(valid, data, 0.), valid


class Fusion(nn.Module):
    def __init__(self, width, mode):
        super().__init__()
        self.mode = mode
        if mode in ("concat", "gated"):
            self.project = nn.Conv2d(2 * width + 1, width, 1)

    def forward(self, radar, optical, valid):
        optical = torch.where(valid, optical, 0.)
        if self.mode == "fixed":
            return radar + optical, None
        projected = self.project(torch.cat([radar, optical, valid.to(radar.dtype)], dim=1))
        if self.mode == "concat":
            return projected, None
        effective_gate = torch.where(valid, torch.sigmoid(projected), 0.)
        return radar + effective_gate * optical, effective_gate


class FusionUNet(nn.Module):
    def __init__(self, mode="gated", width=16):
        super().__init__()
        if mode not in ("concat", "fixed", "gated"):
            raise ValueError("Unknown fusion mode")
        self.sar = block(2, width)
        self.opt = block(3, width)
        self.deep_s = block(width, 2 * width)
        self.deep_o = block(width, 2 * width)
        self.skip = Fusion(width, mode)
        self.bottom = Fusion(2 * width, mode)
        self.decoder = nn.Sequential(block(3 * width, width), nn.Conv2d(width, 1, 1))

    def encode_sar(self, sar, valid):
        sar, valid = sanitize(sar, valid)
        shallow = self.sar(torch.cat([sar, valid.to(sar.dtype)], dim=1))
        return shallow, self.deep_s(F.max_pool2d(shallow, 2))

    def decode(self, shallow, deep):
        enlarged = F.interpolate(deep, size=shallow.shape[-2:], mode="nearest")
        return self.decoder(torch.cat([shallow, enlarged], dim=1))

    def sar_only(self, sar, sar_valid):
        return self.decode(*self.encode_sar(sar, sar_valid))

    def forward(self, sar, optical, optical_valid, sar_valid, *, return_gates=False):
        if return_gates and self.skip.mode != "gated":
            raise ValueError("Only gated fusion exposes learned gates")
        shallow, deep = self.encode_sar(sar, sar_valid)
        optical, valid = sanitize(optical, optical_valid)
        features = torch.where(valid, self.opt(optical), 0.)
        # Require the whole 2x2 support at the coarse fusion site.
        coarse_valid = F.avg_pool2d(valid.float(), 2) == 1
        coarse = self.deep_o(F.max_pool2d(features, 2))
        fused_skip, shallow_gate = self.skip(shallow, features, valid)
        fused_bottom, deep_gate = self.bottom(deep, coarse, coarse_valid)
        logits = self.decode(fused_skip, fused_bottom)
        if return_gates:
            return logits, {"shallow": shallow_gate, "deep": deep_gate}
        return logits

"""Dual-branch network with relative radar intensity as its second radar channel."""
import numpy as np
import torch
from torch import nn
from .fusion_unet import FusionUNet
from .radar_features import sar_relative

class RelativeGated(FusionUNet):
    def __init__(self, width=16):
        super().__init__("gated", width)
        self.sar[0] = nn.Conv2d(3, width, 3, padding=1)

    def initialize_from(self, reference):
        shared = dict(reference.state_dict())
        raw, validity = shared["sar.0.weight"].split(1, dim=1)
        shared["sar.0.weight"] = torch.cat([raw, torch.zeros_like(raw), validity], dim=1)
        self.load_state_dict(shared)

    def forward(self, sar, optical, optical_valid, sar_valid):
        # The historical scoring interface supplies repeated raw / 255 tensors.
        # Precomputed training and regional inference supply both SAR channels.
        if sar.shape[1] == 1:
            original = (sar[:, 0] * 255).detach().cpu().numpy()
            valid = sar_valid[:, 0].detach().cpu().numpy()
            relative = np.stack([sar_relative(x, v)[0] for x, v in zip(original, valid)])
            sar = torch.cat([sar, torch.as_tensor(relative, device=sar.device)[:,None]], dim=1)
        return super().forward(sar, optical, optical_valid, sar_valid)

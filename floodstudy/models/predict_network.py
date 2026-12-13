"""CPU tiled inference with the original 256-pixel core and 16-pixel halo."""
import argparse
from pathlib import Path
import numpy as np
import torch
from .gated_network import RelativeGated
from ..paths import MODELS

def predict(source, weights, destination):
    torch.set_num_threads(2)
    ckpt=torch.load(weights, map_location="cpu", weights_only=True)
    net=RelativeGated(ckpt["width"]).to("cpu",memory_format=torch.channels_last)
    net.load_state_dict(ckpt["model"])
    net.eval()
    halo=16
    with np.load(source, allow_pickle=False) as d:
        radar, rgb, opt, valid = (d[k] for k in ("sar","rgb","optical_valid","sar_valid"))
    h, w = valid.shape
    assert radar.shape == (2,h,w) and rgb.shape == (3,h,w)
    assert np.isfinite(radar).all() and (radar >= 0).all() and (radar <= 1).all()

    def pad(data):
        return np.pad(data, ((0,0),(halo,halo+(-h)%256),(halo,halo+(-w)%256)))
    inputs = [pad(radar), pad(rgb),
              pad(opt[None]), pad(valid[None])]

    @torch.inference_mode()
    def window(r, c, height, width):
        tensors = [torch.from_numpy(np.ascontiguousarray(x[:,r:r+height+2*halo,c:c+width+2*halo]))[None] for x in inputs]
        p = net(tensors[0], tensors[1].float()/255, tensors[2], tensors[3]).sigmoid()
        return p[0,0,halo:halo+height,halo:halo+width].numpy()

    scores = np.empty((h,w), dtype=np.float32)
    for r in range(0,h,256):
        for c in range(0,w,256):
            dh, dw = min(256,h-r), min(256,w-c)
            scores[r:r+dh,c:c+dw] = window(r,c,256,256)[:dh,:dw]

    scores[~valid]=-9999
    np.save(destination,scores)

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--weights",type=Path,default=MODELS/"gated_network.pt")
    a=parser.parse_args()
    predict(a.scene,a.weights,a.output)

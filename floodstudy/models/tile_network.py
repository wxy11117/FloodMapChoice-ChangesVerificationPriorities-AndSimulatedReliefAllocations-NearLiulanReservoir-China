"""Write four network probability arrays per tile for a given edge-mask placement."""
import argparse
from pathlib import Path
import numpy as np
import torch
from .gated_network import RelativeGated
from .optical_mask import optical_mask
from ..paths import MODELS


def score(tiles, ids, seed, out, weights):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(weights,map_location="cpu",weights_only=True)
    model = RelativeGated(checkpoint["width"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    def expand(a):
        return torch.from_numpy(a).to(device).unsqueeze(0).expand(4,-1,-1,-1)
    out.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        for tile in ids:
            with np.load(tiles/f"{tile}.npz") as d:
                support = d["support"]
                visible = np.stack([optical_mask(d["optical_valid"],support,tile,level,seed)
                                    for level in (0,.2,.4,.6)])
                scores = model(expand(d["sar"][None]).float()/255,expand(d["rgb"]).float()/255,
                               torch.from_numpy(visible[:,None]).to(device),expand(d["sar_valid"][None]))
                np.save(out/f"{tile}.npy",scores.sigmoid()[:,0].cpu().numpy()[:,support])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for n in ("tiles","out"):
        parser.add_argument("--"+n,type=Path,required=True)
    parser.add_argument("--ids",nargs="+",type=int,required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--weights",type=Path,default=MODELS/"gated_network.pt")
    a=parser.parse_args()
    score(a.tiles,a.ids,a.seed,a.out,a.weights)

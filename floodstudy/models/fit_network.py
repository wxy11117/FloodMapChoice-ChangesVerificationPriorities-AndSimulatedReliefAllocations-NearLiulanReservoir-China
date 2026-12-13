"""Train the relative gated network with the published twelve-epoch schedule."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from .gated_network import RelativeGated
from .radar_features import sar_relative
from . import training as old

def fit(cache, output):
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    ids, tiles = old.read_tiles(cache)
    banks = {}
    metas = []
    for key in ("rgb", "sar", "sar_valid", "support", "label"):
        tensor = torch.from_numpy(np.stack([t[key] for t in tiles])).to(device)
        banks[key] = tensor if key == "rgb" else tensor[:, None]
    relative = []
    for tile, sample in zip(ids, tiles):
        channel, meta = sar_relative(sample["sar"], sample["sar_valid"])
        relative.append(channel)
        metas.append(dict(id=tile, **meta))
    with (output/"train_relative_windows.csv").open("w", newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=metas[0]); w.writeheader(); w.writerows(metas)
    rel = torch.from_numpy(np.stack(relative)).to(device)[:,None]
    raw = banks["sar"].float()/255
    radar = torch.cat([raw, rel], dim=1)
    baseline = old.paired_models(device)["gated"]
    model = RelativeGated(old.WIDTH)
    model.initialize_from(baseline)
    model = model.to(device,memory_format=torch.channels_last)
    with torch.no_grad():
        args = (banks["rgb"][:2].float().contiguous(memory_format=torch.channels_last)/255,
                torch.from_numpy(np.stack([t["optical_valid"] for t in tiles[:2]])).to(device)[:,None],
                banks["sar_valid"][:2])
        diff=(model(radar[:2],*args)-baseline(raw[:2],*args)).abs().max().item()
        assert diff <= 1e-5, diff
    del baseline
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    with (output/"training_curves.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow(["epoch","steps","mean_batch_loss","added_missing_pixels","originally_visible_scored_pixels"])
        for epoch in range(old.EPOCHS):
            masks=[]
            removed=eligible=0
            for i,(tile,sample) in enumerate(zip(ids,tiles)):
                v,s=sample["optical_valid"],sample["support"]
                mask=old.optical_mask(v,s,tile,old.LEVELS[(i+epoch)%4],old.SEED+epoch+1)
                masks.append(mask)
                removed+=int((s & v & ~mask).sum()); eligible+=int((s & v).sum())
            mask_bank=torch.from_numpy(np.stack(masks)).to(device)[:,None]
            order=np.random.default_rng(old.SEED+epoch).permutation(len(ids))
            total=torch.zeros((),device=device)
            steps=0
            for start in range(0,len(order),old.BATCH):
                ix=torch.as_tensor(order[start:start+old.BATCH],device=device)
                rgb=banks["rgb"][ix].float().contiguous(memory_format=torch.channels_last)/255
                optimizer.zero_grad(set_to_none=True)
                logits=model(radar[ix],rgb,mask_bank[ix],banks["sar_valid"][ix])
                loss=old.loss_function(logits,banks["label"][ix].float(),banks["support"][ix])
                loss.backward()
                optimizer.step()
                total+=loss.detach()
                steps+=1
            mean=float(total)/steps
            assert np.isfinite(mean)
            w.writerow([epoch+1,steps,mean,removed,eligible]); f.flush()
            print(epoch+1,steps,mean,flush=True)
    path=output/"gated_network.pt"
    torch.save(dict(mode="gated_relative",width=old.WIDTH,epoch=old.EPOCHS,seed=old.SEED,model=model.cpu().state_dict()),path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fit(args.tiles, args.out)

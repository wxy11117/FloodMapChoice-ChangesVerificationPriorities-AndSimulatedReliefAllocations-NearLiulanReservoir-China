"""Apply the two frozen classifiers to prepared afternoon and evening inputs."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import rasterio

from .paths import DATA, MODELS, ROOT


def classify(inputs, out, network_python=sys.executable):
    inputs, out = Path(inputs).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    settings = json.loads((DATA / "benchmark/model_settings.json").read_text())
    cutoffs = settings["probability_cutoffs"]
    forest = joblib.load(MODELS / "matched_forest.joblib")["classifier"].set_params(n_jobs=1)
    with rasterio.open(DATA / "spatial/observation_masks.tif") as src:
        profile = dict(src.profile, count=1, nodata=255, dtype="uint8", compress="deflate")
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("AIRSAT", "GF3B"):
            scene = inputs / (name + ".npz")
            scores_file = Path(tmp) / (name + ".npy")
            subprocess.run([str(network_python), "-B", "-m", "floodstudy.models.predict_network",
                            str(scene), str(scores_file)], cwd=ROOT, check=True)
            with np.load(scene, allow_pickle=False) as inputs_for_scene:
                shared = inputs_for_scene["shared"]
                nonwater = inputs_for_scene["nonwater"][shared]
                rgb = inputs_for_scene["rgb"][:, shared].T
                radar = inputs_for_scene["sar"][0, shared] * 255
                features = np.column_stack([radar, rgb, np.zeros(len(rgb))]).astype(np.float32)
            probabilities = {"net": np.load(scores_file)[shared], "rf": forest.predict_proba(features)[:, 1]}
            for model, scores in probabilities.items():
                candidate = np.full(shared.shape, 255, dtype=np.uint8)
                candidate[shared] = nonwater & (scores.astype(np.float64) > cutoffs[model])
                dest = out / f"candidate_{name.lower()}_{model}.tif"
                with rasterio.open(dest, "w", **profile) as dataset:
                    dataset.write(candidate, 1)
                    dataset.set_band_description(1, "Candidate newly inundated, paired domain")
                print(f"{dest.name}: {int(np.count_nonzero(candidate == 1)):,} candidate pixels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--network-python", default=sys.executable, help="Python interpreter containing PyTorch")
    args = parser.parse_args()
    classify(args.inputs, args.out, args.network_python)

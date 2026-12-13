"""Figure 2. Four acquisitions/classifier comparisons on shared reference cells."""
import rasterio
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import BoundaryNorm, ListedColormap
from ..paths import DATA

def draw():
    table = pd.read_csv(DATA / "spatial/overlap_counts.csv").query("zone == 'all'").set_index(["scene", "model"])
    colors = ["#dfe5e7", "#bd6229", "#3784ae", "#552c73"]
    labels = ["Both negative", "Model only", "Reference only", "Both positive", "Outside shared support"]
    cmap = ListedColormap(colors)
    cmap.set_bad("white")
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 7.55), sharex=True, sharey=True)
    fig.subplots_adjust(left=.12, right=.97, bottom=.155, top=.951, hspace=.31, wspace=.06)
    with rasterio.open(DATA / "spatial/comparison_30m.tif") as src:
        bands = {name: i for i, name in enumerate(src.descriptions, 1)}
        assert src.crs.to_epsg() == 32649 and src.res == (30, 30)
        ref = src.read(bands["reference"])
        extent = np.array([src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]) / 1000
        shared = None
        for i, (scene, model) in enumerate([("AIRSAT","net"), ("AIRSAT","rf"), ("GF3B","net"), ("GF3B","rf")]):
            ax = axes.flat[i]
            pred = src.read(bands[f"{scene}_{model}"])
            valid = (pred <= 1) & (ref <= 1)
            if shared is None:
                shared = valid
            np.testing.assert_array_equal(shared, valid)
            row = table.loc[scene, model]
            classes = (pred + 2 * ref)[valid]
            counts = np.bincount(classes, minlength=4)
            np.testing.assert_array_equal(counts, row[["neither", "candidate_only", "reference_only", "both"]])
            assert valid.sum() == row.cells == 61639 and row.reference == 4617
            assert counts[3] == [39, 134, 113, 287][i]
            raster = np.ma.masked_where(~valid, pred + 2 * ref)
            ax.imshow(raster, extent=extent, cmap=cmap, norm=BoundaryNorm(np.arange(-.5, 4.5), 4),
                      interpolation="nearest", origin="upper", rasterized=True)
            source = "AIRSAT-05 · 15:01" if scene == "AIRSAT" else "GF-3B HH · 18:48"
            method = "Gated network" if model == "net" else "Matched forest"
            ax.set_title(f"({chr(97+i)})  {source}", fontsize=9.2, fontweight="bold", pad=15)
            ax.text(.5, 1.013, f"{method} · {int(counts[3])} both positive",
                    transform=ax.transAxes, ha="center", fontsize=8)
            ax.set(xticks=[318, 321, 324], yticks=[2532, 2535, 2538, 2541])
            ax.tick_params(length=2.5, pad=2)
            if i % 2 == 0:
                ax.set_ylabel("Northing (km)")
            if i >= 2:
                ax.set_xlabel("Easting (km)")
    handles = [Patch(facecolor=c, edgecolor="#839198", linewidth=.5, label=l)
               for c, l in zip(colors + ["white"], labels)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.013), ncol=3,
               columnspacing=1.3, handlelength=1.15, frameon=False, fontsize=8.5)
    return fig

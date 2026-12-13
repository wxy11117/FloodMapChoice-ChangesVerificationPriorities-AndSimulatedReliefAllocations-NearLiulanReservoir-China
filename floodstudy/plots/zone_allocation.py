"""Figure 3. Full-day quotas on the nine planning zones and ranked net changes."""
import csv
import sqlite3
import numpy as np
import shapely
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from ..paths import DATA

ALLOCATION=DATA/"decision/zone_allocations.csv"
STEM="figure_3_allocation"
NAMES = {"NW": "Northwest", "N": "North", "NE": "Northeast", "W": "West",
         "C": "Central", "E": "East", "SW": "Southwest", "S": "South", "SE": "Southeast"}
INK, GRAY = "#223842", "#4B6069"
GAIN, LOSS = "#246F74", "#9F4E33"
GAIN_FILL, LOSS_FILL = "#DCECE8", "#F2E3D9"


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def zones():
    membership = table(DATA/"spatial/grid_zones.csv")
    group = {r["grid_id"]: r["zone_id"] for r in membership}
    db_path = DATA/"spatial/planning_cells.gpkg"
    with sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True) as db:
        assert db.execute("select srs_id from gpkg_geometry_columns where table_name='grid'").fetchone() == (32649,)
        raw = db.execute("select grid_id, geom from grid").fetchall()
    assert len(raw) == len(group) == len(membership) == 117 and set(group) == {i for i, _ in raw}
    parts = {k: [] for k in NAMES}
    for cell_id, blob in raw:
        assert blob[:2] == b"GP" and not (blob[3] & 0x10)
        envelope_size = (0, 32, 48, 48, 64)[(blob[3] >> 1) & 7]
        cell = shapely.from_wkb(blob[8 + envelope_size:])
        assert cell.is_valid and not cell.is_empty
        parts[group[cell_id]].append(cell)
    shapes = {k: shapely.union_all(v) for k, v in parts.items()}
    assert all(p.geom_type == "Polygon" and p.is_valid and not p.interiors for p in shapes.values())
    area = shapely.union_all(list(shapes.values())).area
    np.testing.assert_allclose(area, sum(p.area for v in parts.values() for p in v), atol=0.01, rtol=0)
    assert round(area / 1e6, 4) == 99.9587
    return parts, shapes


def quotas():
    full = [r for r in table(ALLOCATION) if r["policy"] == "full"]
    result = {}
    for method in ("gated", "M1matched"):
        rows = [r for r in full if r["method"] == method]
        assert len(rows) == len(NAMES) and {r["zone_id"] for r in rows} == set(NAMES)
        result[method] = {r["zone_id"]: int(r["new_quota"]) for r in rows}
        assert sum(result[method].values()) == 181
    before, after = result["gated"], result["M1matched"]
    change = {k: after[k] - before[k] for k in NAMES}
    for r in full:
        if r["method"] == "M1matched":
            assert (before[r["zone_id"]], change[r["zone_id"]], int(r["locked"])) == (
                int(r["old_quota"]), int(r["delta_quota"]), 0)
    assert sum(change.values()) == 0 and sum(max(0, v) for v in change.values()) == 51
    return before, after, change


def cartography(fig, parts, shapes, before, after, change):
    ax = fig.add_axes([.035, .06, .405, .78])
    ax.set_aspect("equal")
    ax.set_xlim(317150, 326000)
    ax.set_ylim(2530270, 2543940)
    ax.set_axis_off()
    for k, zone in shapes.items():
        shade = GAIN_FILL if change[k] > 0 else LOSS_FILL
        seam = "#C4DCD6" if change[k] > 0 else "#E4CDC0"
        for cell in parts[k]:
            ax.add_patch(Polygon(np.asarray(cell.exterior.coords), facecolor=shade, edgecolor=seam,
                                 linewidth=.37, zorder=1))
        ax.add_patch(Polygon(np.asarray(zone.exterior.coords), facecolor="none", edgecolor="#748789",
                             linewidth=.68, zorder=2))
        x, y = zone.centroid.coords[0]
        for offset, label, size, color in (
                (310, k, 9.8, INK), (-380, f"{before[k]} → {after[k]}", 8.1, INK)):
            ax.text(x, y+offset, label, ha="center", va="center", fontsize=size,
                    weight="bold", color=color, zorder=4,
                    bbox=dict(facecolor=shade, edgecolor="none", pad=.7))
    start, y = 317550, 2530660
    ax.plot([start, start+2000], [y, y], color=INK, lw=1.15, solid_capstyle="butt")
    for endpoint in (start, start+2000):
        ax.plot([endpoint, endpoint], [y, y+118], color=INK, lw=.8)
    ax.text(start+2200, y+55, "2 km", fontsize=7.6, va="center", color=GRAY)
    ax.annotate("", xy=(325080, y+325), xytext=(325080, y-70),
                arrowprops=dict(arrowstyle="-|>", lw=.8, mutation_scale=7, color=INK))
    ax.text(325310, y+70, "N", weight="bold", fontsize=7.7, va="center")


def balance(fig, change):
    ax = fig.add_axes([.505, .08, .467, .73])
    ax.set_xlim(-19, 47)
    ax.set_ylim(-.65, 10.95)
    ax.set_axis_off()
    for first, sign, color, header in ((9.28, -1, LOSS, "Quota decreases"),
                                       (3.93, 1, GAIN, "Quota increases")):
        keys = sorted((k for k in change if sign*change[k] > 0),
                      key=lambda k: -abs(change[k]))
        y_head = first+1.05
        total = sum(change[k] for k in keys)
        ax.text(-19, y_head, header, fontsize=8.8, weight="bold", color=color, va="center")
        ax.text(47, y_head, f"{total:+d} packs".replace("-", "−"), fontsize=8.7,
                weight="bold", ha="right", va="center", color=color)
        ax.plot([-19, 47], [y_head-.41]*2, color="#CBD7D7", lw=.6)
        for i, k in enumerate(keys):
            y = first - i*.90
            mag = abs(change[k])
            ax.text(-19, y, NAMES[k], fontsize=8.2, va="center")
            ax.barh(y, mag, left=0, height=.38, facecolor=color, edgecolor="none")
            ax.text(mag+1.2, y, f"{change[k]:+d}".replace("-", "−"), weight="bold",
                    fontsize=8.15, va="center", color=color)


def draw():
    parts, shapes = zones()
    before, after, change = quotas()
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "svg.fonttype": "path", "svg.hashsalt": STEM,
                         "font.size": 8.2, "text.color": INK, "figure.facecolor": "white"})
    fig = plt.figure(figsize=(16/2.54, 9.0/2.54))
    for x, letter, heading, sub in (
            (.035, "A", "Full-day quotas by zone", "Gated U-Net → matched forest (packs)"),
            (.505, "B", "Net change in allocation", "51 of 181 packs reassigned (28.18%)")):
        fig.text(x, .944, letter, fontsize=10.7, weight="bold", va="center", color=GRAY)
        fig.text(x+.033, .944, heading, fontsize=10.0, weight="bold", va="center")
        fig.text(x, .875, sub, fontsize=8.0, va="center", color=GRAY)
    cartography(fig, parts, shapes, before, after, change)
    balance(fig, change)
    return fig

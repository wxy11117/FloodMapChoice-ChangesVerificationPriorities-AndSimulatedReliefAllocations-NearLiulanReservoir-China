"""Figure 1. Tile footprints, paired study coverage and acquisition timeline."""
import json
import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter
from pyproj import Geod, Transformer
from ..paths import DATA

INK, PAIR, UNKNOWN, STRIPE = "#253640", "#428c85", "#e6e4e0", "#b1aea8"
with rasterio.open(DATA/"spatial/observation_masks.tif") as src:
    aoi, optical, sar, paired=src.read().astype(bool)
    left,bottom,right,top=src.bounds
assert np.array_equal(paired,aoi & optical & sar) and paired.sum()==724449
unknown = aoi & ~paired
extent=np.array([left,right,bottom,top])/1000
ring=np.array(json.loads((DATA/"spatial/study_window.geojson").read_text(encoding="utf-8"))["features"][0]["geometry"]["coordinates"][0])
proj=Transformer.from_crs(4326,32649,always_xy=True)
bx,by=(np.array(v)/1000 for v in proj.transform(*ring.T))
yy,xx=np.ogrid[:aoi.shape[0],:aoi.shape[1]]
def swatch(color):
    return Patch(facecolor=color,edgecolor="none")
class CoverageKey(HandlerPatch):
    """Draw diagonal strokes explicitly so vector export preserves the legend."""
    def create_artists(self, legend, original, xdescent, ydescent, width, height, fontsize, trans):
        left, bottom = -xdescent, -ydescent
        artists = [Rectangle((left,bottom),width,height,facecolor=UNKNOWN,edgecolor=STRIPE,linewidth=.35,transform=trans)]
        for start in np.arange(-height,width,height*.65):
            lo, hi = max(0.,-start), min(height,width-start)
            if hi > lo:
                artists.append(Line2D([left+start+lo,left+start+hi],[bottom+lo,bottom+hi],
                                      color=STRIPE,linewidth=.5,transform=trans))
        return artists


unkey=Patch(facecolor=UNKNOWN,edgecolor=STRIPE,linewidth=.35)

def paint(arr, mask, color):
    arr[mask] = np.round(255*np.array(to_rgb(color))).astype("uint8")


def background(arr):
    paint(arr, ~aoi, "white")
    paint(arr, unknown, UNKNOWN)
    paint(arr, unknown & ((xx - yy) % 32 < 4), STRIPE)
    return arr


def map_panel(ax,arr,labels=True):
    ax.imshow(arr, extent=extent, interpolation="nearest", aspect="equal")
    ax.plot(bx,by, color=INK,lw=.55)
    ax.set(xlim=(extent[0]-.12,extent[1]+.12),ylim=(extent[2]-.12,extent[3]+.12),
           xticks=[318,321,324],yticks=[2532,2536,2540])
    ax.tick_params(pad=2,length=2,labelleft=labels)
    ax.set_xlabel("Easting (km)",labelpad=2)
    if labels: ax.set_ylabel("Northing (km)",labelpad=2)
    # Use unobtrusive white backing so the scale remains legible over imagery.
    ax.plot([.06,.06+2/(np.diff(ax.get_xlim())[0])],[.057,.057],transform=ax.transAxes,lw=3.2,color="white")
    ax.plot([.06,.06+2/(np.diff(ax.get_xlim())[0])],[.057,.057],transform=ax.transAxes,lw=1.4,color=INK)
    ax.text(.06,.078,"2 km",transform=ax.transAxes,fontsize=6.4,bbox=dict(fc="white",ec="none",pad=.5))
    ax.text(.935,.935,"N",ha="center",transform=ax.transAxes,fontsize=7,weight="bold",bbox=dict(fc="white",ec="none",pad=.4))
    ax.annotate("",(.935,.929),(.935,.867),xycoords="axes fraction",arrowprops=dict(arrowstyle="-|>",color=INK,lw=.9))


def title(ax,s):
    ax.set_title(s,loc="left",weight="bold",fontsize=8.6,pad=6)


def draw():
    fig=plt.figure(figsize=(6.45,5.36))
    ax=fig.add_axes([.09,.405,.435,.473])
    detail=fig.add_axes([.63,.405,.31,.492])
    tiles=pd.read_csv(DATA/"benchmark/tile_index.csv")
    assert (len(tiles),sum(tiles.label_west>114),sum(tiles.grid_status=="quarantine"))==(1000,466,9)
    for group,c in [(tiles[tiles.grid_status=="regular"],"#347980"),(tiles[tiles.grid_status=="quarantine"],"#c85822")]:
        polygons=[[(w,s),(e,s),(e,n),(w,n)] for w,s,e,n in group[["label_west","label_south","label_east","label_north"]].itertuples(index=False,name=None)]
        ax.add_collection(PolyCollection(polygons,facecolors=c,edgecolors=c,linewidths=.16,zorder=3))
    ax.scatter(ring[:-1,0].mean(),ring[:-1,1].mean(),marker="*",s=65,color="#b75c26",zorder=4)
    ax.text(109.52,23.12,"Hengzhou",fontsize=8,weight="bold")
    ax.text(112.9,29.65,"West · 534",fontsize=7.4,ha="center")
    ax.text(116.12,27.65,"East · 466",fontsize=7.4,ha="center")
    ax.text(116.12,27.28,"9 quarantined",fontsize=6.4,ha="center",color="#9c441b")
    ax.set(xlim=(108.5,117.7),ylim=(22.15,30.1),xticks=[110,113,116],yticks=[23,26,29],aspect=1/np.cos(np.deg2rad(26)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:.0f}°E"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,pos:f"{y:.0f}°N"))
    ax.grid(color="#d9dfe0",ls=":",lw=.55);ax.tick_params(length=2,pad=2)
    end_lon=Geod(ellps="WGS84").fwd(114.6,22.70,90,200000)[0]
    ax.plot([114.6,end_lon],[22.70,22.70],color=INK,lw=1.5)
    ax.text((114.6+end_lon)/2,22.90,"200 km",fontsize=6.4,ha="center")
    title(ax,"A   Benchmark tiles and event site")
    cover=np.full((*paired.shape,3),255,dtype=np.uint8)
    paint(cover,paired,PAIR)
    map_panel(detail,background(cover));title(detail,"B   Liulan study area")
    fig.text(.785,.945,"109.22–109.30°E  ·  22.88–22.99°N",fontsize=6.7,ha="center")
    fig.legend([swatch(PAIR),unkey],["Paired  58.68 km²","Unpaired  41.28 km²"],loc="center",
               handler_map={unkey:CoverageKey()},bbox_to_anchor=(.763,.309),ncol=2,frameon=False,fontsize=6.7,handlelength=1.35,columnspacing=.85)
    fig.text(.763,.277,"58.70% paired  ·  WGS 84 / UTM 49N",ha="center",fontsize=6.6)
    fig.text(.07,.235,"C   July 2026 event timeline",weight="bold",fontsize=8.6)
    fig.text(.94,.235,"Local time (UTC+8)  ·  chronological order",ha="right",fontsize=6.5)
    items=[("03 Jul","Sentinel-2C","o"),("04 Jul","Sentinel-1D","o"),("06 Jul","Flood event","D"),
           ("07 Jul · 15:01","AIRSAT-05 VV","o"),("07 Jul · 18:48","GF-3B HH/HV","o"),
           ("08 Jul · 08:00","Decision cutoff","s"),("16 Jul","Sentinel-1D","o"),("17 Jul","Reference released","^")]
    cols={"o":"#337c86","D":"#974f32","s":"#6b5390","^":"#627531"}
    for row in range(2):
        y=.168-.093*row
        fig.add_artist(Line2D([.083,.80],[y,y],transform=fig.transFigure,color="#ccd5d6",lw=.8))
        for col in range(4):
            date,label,m=items[4*row+col]; x=.083+.235*col
            fig.add_artist(Line2D([x],[y],transform=fig.transFigure,marker=m,color=cols[m],ms=4.8,lw=0))
            fig.text(x+.014,y+.009,date,weight="bold",fontsize=7)
            fig.text(x+.014,y-.021,label,fontsize=7.1,bbox=dict(fc="white",ec="none",pad=.35))
    return fig

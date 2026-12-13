"""Prepare both July 7 radar passes and the pre-flood optical inputs on the Liulan grid."""
import argparse
import json
from pathlib import Path
import numpy as np
import rasterio as rio
from pyproj import Transformer
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from rasterio.warp import reproject, Resampling, transform_bounds
from .paths import DATA
from .models.radar_features import sar_relative
from .radar_aggregation import aggregate

CRS = "EPSG:32649"
RING = np.array(json.loads((DATA/"spatial/study_window.geojson").read_text(encoding="utf8"))["features"][0]["geometry"]["coordinates"][0])
BOX = (*RING.min(axis=0), *RING.max(axis=0))
INV = Transformer.from_crs(CRS, 4326, always_xy=True)
xmin, ymin, xmax, ymax = transform_bounds(4326, CRS, *BOX, densify_pts=50)
x0, y0 = np.floor(xmin/9)*9, np.ceil(ymax/9)*9
T = from_origin(x0, y0, 9, 9)
SHAPE = (int(np.ceil((y0-ymin)/9)), int(np.ceil((xmax-x0)/9)))


def centers(t, shape):
    rows, cols = np.indices(shape)
    x, y = t * (cols + .5, rows + .5)
    lon, lat = INV.transform(x, y)
    aoi = (lon >= BOX[0]) & (lon <= BOX[2]) & (lat >= BOX[1]) & (lat <= BOX[3])
    return aoi, x, y


def warp(src, transform, crs, method, nd, dtype="float32", dst_nd=0):
    out = np.empty(SHAPE, dtype=dtype)
    reproject(src, out, src_transform=transform, src_crs=crs, src_nodata=nd, dst_transform=T,
              dst_crs=CRS, dst_nodata=dst_nd, resampling=method, ERROR_THRESHOLD=0)
    return out


def sar_stack(path):
    with rio.open(path) as ds:
        assert ds.nodata is None and ds.dtypes == ("uint16",)
        win = from_bounds(BOX[0]-.002,BOX[1]-.002,BOX[2]+.002,BOX[3]+.002, ds.transform).round_offsets().round_lengths()
        dn = ds.read(1, window=win)
        tr = ds.window_transform(win)
        frac = warp((dn>0).astype("uint8"), tr, ds.crs, Resampling.average, None, dst_nd=-1)
        weighted = warp(dn, tr, ds.crs, Resampling.average, None, dst_nd=-1)
        mean = np.divide(weighted, frac, out=np.zeros_like(weighted), where=frac>0)
    use = AOI & (frac > 0)
    assert np.all(mean[use]>0) and np.all((frac>=0)&(frac<=1))
    rel = np.zeros_like(mean)
    for r in range(0, SHAPE[0], 256):
        for c in range(0, SHAPE[1], 256):
            s = np.s_[r:r+256,c:c+256]
            rel[s], _ = sar_relative(mean[s],use[s])
    assert np.all(rel[~use]==0) and np.all((rel>=0)&(rel<=1))
    return use,mean,rel


def optical(folder):
    item = json.loads((folder/"source_stac_item.json").read_text(encoding="utf-8"))
    assert item["properties"]["earthsearch:boa_offset_applied"] is True
    meta = item["assets"]
    with rio.open(folder/"SCL.tif") as scl:
        assert scl.nodata == 0
        s = warp(scl.read(1), scl.transform,scl.crs,Resampling.nearest,0,"uint8")
        with rio.open(folder/"B04.tif") as r:
            cls = np.zeros(r.shape,"uint8")
            reproject(scl.read(1),cls,src_transform=scl.transform,src_crs=scl.crs,dst_transform=r.transform,dst_crs=r.crs,
                      src_nodata=0,dst_nodata=0,resampling=Resampling.nearest)
            tr,crs = r.transform,r.crs
    raw, scales = [], []
    valid = np.isin(cls,[4,5,6])
    for band, key in zip(("B04","B03","B02"),("red","green","blue")):
        b = meta[key]["raster:bands"][0]
        with rio.open(folder/(band+".tif")) as d:
            assert d.nodata==b["nodata"]==0 and d.transform==tr and d.crs==crs
            a=d.read(1)
            valid &= (d.read_masks(1)>0)&(a!=b["nodata"])
            raw.append(a)
            assert b["scale"]==d.scales[0]==0.0001 and b["offset"]==-0.1 and d.offsets[0]==0 and "already includes BOA offset" in d.tags()["radiometry"]
            scales.append((d.scales[0],d.offsets[0]))
    # Any valid area in the destination, additionally require a clear destination center.
    frac = warp(valid.astype("uint8"),tr,crs,Resampling.average,None,dst_nd=-1)
    good = AOI & np.isin(s,[4,5,6]) & (frac>0)
    ref = np.stack([warp(np.where(valid,a,0).astype("uint16"),tr,crs,Resampling.average,0)*sc+off
                    for a,(sc,off) in zip(raw,scales)])
    rgb = np.rint(255*np.clip(ref/0.30,0,1)).astype("uint8")
    rgb[:,~good]=0
    ref[:,~good]=-9999
    return rgb,good,scales

def ndwi(folder, optical_valid):
    item=json.loads((folder/'source_stac_item.json').read_text(encoding='utf8'))
    with rio.open(folder/'B03.tif') as g, rio.open(folder/'B08.tif') as n, rio.open(folder/'SCL.tif') as s:
        assert n.shape == g.shape and n.transform == g.transform and n.crs == g.crs
        for band, key, ds in [('B03','green',g),('B08','nir',n)]:
            assert item['assets'][key]['href'].endswith(band+'.tif')
            assert ds.scales[0] == .0001 and ds.offsets[0] == 0 and ds.nodata == 0
            assert 'already includes BOA offset' in ds.tags()['radiometry']
        scl = regrid(s.read(1),s.transform,s.crs,0,np.zeros(g.shape,'uint8'),Resampling.nearest,
                      dst_transform=g.transform,dst_crs=g.crs)
        green,nir=g.read(1),n.read(1)
        ok = np.isin(scl,[4,5,6]) & (green>0) & (nir>0) & (g.read_masks(1)>0) & (n.read_masks(1)>0)
        def mean(arr):
            return regrid(np.where(ok,arr,0),g.transform,g.crs,0,np.zeros(SHAPE,'float32'),Resampling.average)
        ga,na=mean(green),mean(nir)
    good=(ga+na>0)&optical_valid
    result=np.full(SHAPE,-9999,'float32')
    np.divide(ga-na,ga+na,out=result,where=good)
    return result,good


AOI, _, _ = centers(T, SHAPE)

def regrid(src, transform, crs, nodata, dest, method, **target):
    reproject(src, dest, src_transform=transform, src_crs=crs, src_nodata=nodata,
              dst_nodata=0, resampling=method, **(target or dict(dst_transform=T,dst_crs=CRS)))
    return dest

def proxy(mean, valid, endpoints):
    lo, hi = np.percentile(mean[valid], [2, 98])
    a, _, b = endpoints
    values = np.clip(a+(mean-lo)*(b-a)/(hi-lo),0,255).astype("float32") / 255
    values[~valid] = 0
    return values

def run(optical_folder, afternoon, evening, out):
    out.mkdir(parents=True,exist_ok=True)
    rgb, optical_valid, _ = optical(optical_folder)
    water, valid_water = ndwi(optical_folder, optical_valid)
    air_valid, air_mean, air_local = sar_stack(afternoon)
    with rio.open(DATA/"spatial/observation_masks.tif") as geo:
        if geo.shape != SHAPE or geo.transform != T or geo.crs.to_epsg()!=32649:
            raise ValueError("Unexpected Liulan grid")
        mean, fraction, _, _ = aggregate(evening, geo)
    gf_valid = AOI & (fraction > 0)
    gf_local = np.zeros_like(mean)
    for row in range(0, SHAPE[0], 256):
        for col in range(0, SHAPE[1], 256):
            region = np.s_[row:row+256,col:col+256]
            gf_local[region], _ = sar_relative(mean[region],gf_valid[region])
    endpoints=json.loads((DATA/"benchmark/model_settings.json").read_text())["radar_proxy_endpoints"]
    shared = optical_valid & air_valid & gf_valid & valid_water
    nonwater = valid_water & (water<=0)
    for scene, v, dn, local in [("AIRSAT",air_valid,air_mean,air_local),("GF3B",gf_valid,mean,gf_local)]:
        np.savez_compressed(out/(scene+".npz"), sar=np.stack((proxy(dn,v,endpoints),local)),
                            rgb=rgb, optical_valid=optical_valid, sar_valid=v, shared=shared, nonwater=nonwater)
    return int(shared.sum())

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optical",type=Path,required=True)
    parser.add_argument("--afternoon-vv",type=Path,required=True)
    parser.add_argument("--evening-hh",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    print("Paired 9 m pixels:",run(args.optical,args.afternoon_vv,args.evening_hh,args.out))

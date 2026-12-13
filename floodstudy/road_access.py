"""Potential zone handoffs on the pre-event directed road network."""
import json
import networkx as nx
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely as sh
from shapely.geometry import box, LineString, shape
from rasterio.features import shapes
from pyproj import Transformer
from .exposure_overlay import CRS, polygon_members
from .paths import DATA

AOI = DATA/"spatial/study_window.geojson"
ROAD = DATA/"inputs/exposure/roads.gpkg"

def directed(tags,highway):
    motor_types = {'motorway','trunk','primary','secondary','tertiary'}
    eligible = motor_types | {k+'_link' for k in motor_types} | {'residential','unclassified','service','living_street'}
    allow = next((tags[k] for k in ('motorcar','motor_vehicle','vehicle','access') if k in tags),None)
    if highway not in eligible or tags.get('construction') or allow not in (None,'yes','designated','permissive'):
        return False,False
    one = tags.get('oneway:motor_vehicle',tags.get('oneway'))
    if one is None and (highway=='motorway' or tags.get('junction')=='roundabout'):
        one='yes'
    return one not in ('-1','reverse'),one not in ('yes','true','1')

def calculate(mask, out):
    boundary = gpd.read_file(AOI).to_crs(4326)
    aoi = boundary.geometry.segmentize(.0001).to_crs(CRS).iloc[0]
    edges = gpd.read_file(ROAD,layer='network_edges').to_crs(CRS)
    nodes = gpd.read_file(ROAD,layer='network_nodes').to_crs(CRS).set_index('node_id')
    ways = gpd.read_file(ROAD,layer='road_ways')
    tags = dict(zip(ways.osm_way_id,ways.osm_tags_json.map(json.loads)))
    entrance = {}
    graph = nx.DiGraph()
    points = dict(nodes.geometry.items())
    for row in edges.itertuples():
        fwd,rev = directed(tags[row.osm_way_id],row.highway)
        if not (fwd or rev): continue
        line = row.geometry
        assert line.geom_type=='LineString' and len(line.coords)==2
        assert points[row.u].distance(sh.get_point(line,0))<.01 and points[row.v].distance(sh.get_point(line,-1))<.01
        cuts = [(0,row.u),(line.length,row.v)]
        inter = line.intersection(aoi.boundary)
        for i,p in enumerate(sh.get_parts(inter)):
            if p.is_empty: continue
            assert p.geom_type=='Point'
            x=line.project(p)
            ident = row.u if x<1e-7 else row.v if x>line.length-1e-7 else f'entry_{row.segment_id}_{i}'
            if ident not in (row.u,row.v):
                cuts.append((x,ident))
                points[ident]=p
            entrance[ident] = p
        cuts.sort()
        for (a,u),(b,v) in zip(cuts,cuts[1:]):
            assert b>a
            if fwd: graph.add_edge(u,v,length=b-a)
            if rev: graph.add_edge(v,u,length=b-a)
    assert entrance
    dist,paths = nx.multi_source_dijkstra(graph,sorted(entrance),weight='length')
    out_dist,out_paths=nx.multi_source_dijkstra(graph.reverse(copy=False),sorted(entrance),weight='length')
    with rasterio.open(mask) as src:
        val = src.read(1)
        polygons = [p for geom,_ in shapes((val==1).astype('uint8'),mask=val==1,transform=src.transform)
                    for p in polygon_members(sh.make_valid(shape(geom)).intersection(aoi))]
        observed = [p for geom,_ in shapes((val!=255).astype('uint8'),mask=val!=255,transform=src.transform)
                    for p in polygon_members(sh.make_valid(shape(geom)).intersection(aoi))]
    observed_tree = sh.STRtree(observed)
    cover = sh.STRtree(polygons)
    ll = Transformer.from_crs(CRS,4326,always_xy=True)
    west,south,east,north=aoi.bounds
    rows=[]
    for j,(y,Y) in enumerate(zip([south,2535000,2539000],[2535000,2539000,north])):
        for i,(x,X) in enumerate(zip([west,320000,323000],[320000,323000,east])):
            zone = (('SW','S','SE'),('W','C','E'),('NW','N','NE'))[j][i]
            footprint = aoi.intersection(box(x,y,X,Y))
            center=footprint.centroid
            options = sorted((center.distance(p),n) for n,p in nodes.geometry.items() if n in dist and footprint.covers(p))
            row=dict(zone_id=zone,eligible_nodes=len(options),assumed_entries=len(entrance),status='unknown_no_reachable_mapped_node')
            if options:
                center_m,n=options[0]
                path=paths[n]
                ent=path[0]
                paths_geo=[LineString([points[u],points[v]]) for u,v in zip(path,path[1:])]
                route_len=sum(g.length for g in paths_geo)
                assert abs(route_len-dist[n])<.01
                overlap=sum(sum(seg.intersection(cover.geometries[k]).length for k in cover.query(seg,predicate='intersects')) for seg in paths_geo)
                inside=sum(seg.intersection(aoi).length for seg in paths_geo)
                supported=sum(sum(seg.intersection(observed_tree.geometries[k]).length for k in observed_tree.query(seg,predicate='intersects')) for seg in paths_geo)
                assert overlap<=supported+.001 and supported<=inside+.001
                row.update(path_unknown_inside_m=max(0,inside-supported),path_outside_m=max(0,route_len-inside))
                lon,lat=ll.transform(points[n].x,points[n].y)
                elon,elat=ll.transform(points[ent].x,points[ent].y)
                row.update(handoff_node=n,handoff_lon=lon,handoff_lat=lat,entry_node=ent,entry_lon=elon,
                           entry_lat=elat,inbound_km=dist[n]/1000,outbound_km=out_dist.get(n,float('nan'))/1000,
                           exit_node=out_paths[n][0] if n in out_paths else None,
                           path_candidate_m=overlap,center_offset_m=center_m,status='mapped_inbound_scenario')
            rows.append(row)
    result=pd.DataFrame(rows)
    expected = pd.read_csv(DATA/"decision/zone_roads.csv")
    for column in ("inbound_km","outbound_km","path_candidate_m","path_unknown_inside_m","path_outside_m"):
        np.testing.assert_allclose(result[column],expected[column],atol=1e-5,rtol=1e-9)
    result.to_csv(out/"zone_roads.csv",index=False)

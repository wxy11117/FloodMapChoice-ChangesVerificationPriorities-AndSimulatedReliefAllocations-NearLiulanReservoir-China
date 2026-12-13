"""First-day demand, whole-pack apportionment and nine demand/access scenarios."""
import json
import numpy as np
import pandas as pd
from .paths import DATA
from .quota_solver import solver

INIT = DATA / "decision"
P = json.loads((INIT / "protocol.json").read_text(encoding="utf8"))
IDS = P["zone_ids"]
NAMES = dict(zip(IDS, P["zone_names"]))
def rnd(x):
    return int(np.floor(x+.5))


def apportion(values, target):
    """Largest remainders; ties in stable zone ID order."""
    values = np.asarray(values,dtype=float)
    if target<0 or (values<0).any() or (not values.sum() and target):
        raise ValueError("invalid apportionment")
    ideal = values*(target/values.sum()) if values.sum() else values
    x = np.floor(ideal).astype(int)
    order = sorted(range(len(x)),key=lambda i:(-(ideal[i]-x[i]),IDS[i]))
    x[order[:target-x.sum()]] += 1
    assert x.sum()==target
    return x


def zones(grid):
    x = np.searchsorted(P["cuts_e"], grid.e_min, side="right")
    y = np.searchsorted(P["cuts_n"], grid.n_min, side="right")
    return np.asarray([["SW","S","SE"],["W","C","E"],["NW","N","NE"]])[y,x]


def forecast(frame, rate):
    pos = frame.pop_candidate.to_numpy()
    unknown = frame.pop_unknown.to_numpy()
    rows = []
    for factor, fraction in zip(P["unknown_rate_multipliers"],P["aid_fractions"]):
        projected = fraction * (pos + min(1.0,rate*factor)*unknown)
        rows.append(apportion(projected,rnd(projected.sum())))
    return np.array(rows)


def state(source=INIT):
    grid = pd.read_csv(source/"initial_grid.csv")
    grid["zone_id"] = zones(grid)
    q = grid.groupby("zone_id").sum(numeric_only=True).loc[IDS].copy()
    for family,end in (("pop",""),("area","_km2"),("road","_km"),("built","_m2")):
        np.testing.assert_allclose(q[family+"_total"+end],q[family+"_observed"+end]+q[family+"_unknown"+end],rtol=0,atol=.0001)
    rate = float(q.area_candidate_km2.sum()/q.area_observed_km2.sum())
    pop_rate = float(q.pop_candidate.sum()/q.pop_observed.sum())
    d = forecast(q,rate)
    roads = pd.read_csv(source/"zone_roads.csv").set_index("zone_id").loc[IDS]
    reachable = roads.inbound_km.notna() & roads.outbound_km.notna()
    # A measured overlap flags a sensitivity run only. Unobserved path water status is a separate uncertainty.
    risk = roads.path_candidate_m.fillna(0).gt(0) | roads.inbound_km.ge(P["limited_handoff_distance_km"]) | roads.outbound_km.ge(P["limited_handoff_distance_km"])
    unknown_path = (roads.path_unknown_inside_m+roads.path_outside_m)/(1000*roads.inbound_km).where(roads.inbound_km>0)
    risk |= unknown_path.ge(P["limited_path_unknown_fraction"])
    normal = np.where(reachable,P["normal_slots"]*P["motor_pack_load"],P["small_slots_normal"]*P["small_transfer_pack_load"])
    reduced = np.where(reachable,np.where(risk,P["restricted_slots_on_flag"]*P["motor_pack_load"],normal),
                       P["small_slots_restricted"]*P["small_transfer_pack_load"])
    supplemented = np.minimum(normal,reduced+P["extra_small_slots_under_supplement"]*P["small_transfer_pack_load"])
    caps = np.stack([normal,reduced,supplemented])
    priority_ids = sorted(IDS,key=lambda s:(-d[1,IDS.index(s)],s))[:P["priority_zones"]]
    q["priority"] = [int(z in priority_ids) for z in IDS]
    q["cells"] = grid.groupby("zone_id").size()
    q["coverage_pct"] = 100*q.area_observed_km2/q.area_total_km2
    q["road_sensitivity_flag"] = risk
    for col in ("entry_node","handoff_node","handoff_lon","handoff_lat","inbound_km","outbound_km","path_candidate_m","path_unknown_inside_m","status"):
        q[col] = roads[col]
    for i,case in enumerate(P["need_cases"]):
        q["d_"+case] = d[i]
    for i,case in enumerate(P["transport_cases"]):
        q["k_"+case] = caps[i]
    return grid,q,rate,pop_rate


def matrices(q,needs):
    return np.repeat(needs,len(P["transport_cases"]),axis=0),np.tile(
        q[["k_"+s for s in P["transport_cases"]]].to_numpy().T,(len(needs),1))


def solve(q, needs, budget, committed=None):
    d,k = matrices(q,needs)
    return solver(d,k,budget,q.priority,q.pop_total,needs[1],IDS,committed=committed)

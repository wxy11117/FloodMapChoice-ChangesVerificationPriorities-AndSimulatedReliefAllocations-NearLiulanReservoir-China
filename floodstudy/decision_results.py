"""Recompute cell priorities, zone demand, integer allocations and fixed-plan service."""
import numpy as np
import pandas as pd
from . import demand
from .grid_scoring import fit_reference, score_grid
from .paths import DATA
from .quota_solver import evaluate_quota


def score_priorities(grid, exposure, out):
    base = grid.set_index("grid_id",verify_integrity=True).sort_index()
    raw = pd.DataFrame({"aoi_m2":1e6*base.area_total_km2, "common_m2":1e6*base.area_observed_km2})
    for key, name in (("model","gated"),("ref","M1matched")):
        side = exposure.loc[exposure.method.eq(name)].set_index("grid_id",verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(base.index,side.index)
        raw[f"{key}_new_m2"] = 1e6*side.area_candidate_km2
        raw[f"pop_{key}"] = side.pop_candidate
        raw[f"built_{key}"] = side.built_candidate_m2
        raw[f"road_{key}_m"] = 1000*side.road_candidate_km
    raw = raw.reset_index()
    levels = score_grid(raw,fit_reference(raw)).query("weight == 'equal' and not low_coverage")
    paired = levels.pivot(index="grid_id",columns="scenario",values="priority_level").rename(columns={"model":"gated","ref":"forest"})
    paired["change"] = paired.forest-paired.gated
    paired["south"] = base.loc[paired.index,"n_min"] + 1000 <= 2537383.5
    paired.to_csv(out/"verification_priorities.csv")
    south = paired.loc[paired.south,"change"]
    assert len(paired) == 73 and south.value_counts().to_dict() == {0:7,1:21,2:7,3:1}
    return {"eligible_cells":len(paired),"southern_eligible":len(south),"southern_raised":int((south>0).sum())}


def calculate(out, source=DATA/"decision"):
    grid, zones, rate, poprate = demand.state(source)
    exposure = pd.read_csv(source/"grid_exposure.csv")
    result = score_priorities(grid,exposure,out)
    base_needs = demand.forecast(zones,rate)
    counter = zones.copy()
    alt = exposure.query("method == 'M1matched'").groupby("zone_id").pop_candidate.sum()
    counter["pop_candidate"] = alt.loc[zones.index]
    forest_needs = demand.forecast(counter, rate)
    stock = demand.rnd(base_needs[1].sum()*demand.P["primary_stock_fraction"])
    def optimize(needs, lower=None):
        return np.asarray(demand.solve(zones,needs,stock,lower)["robust"]["quota"])
    original = optimize(base_needs)
    locked = demand.apportion(original, stock-demand.rnd(stock*demand.P["reserve_fraction"]))
    reserve = optimize(forest_needs,locked)
    full = optimize(forest_needs)
    def switch(plan):
        return int(np.maximum(plan-original,0).sum())
    tab = pd.DataFrame({"zone":zones.index,"gated":original,"forest":full,"change":full-original})
    tab.to_csv(out/"table_2_zone_allocations.csv",index=False)
    expected = pd.read_csv(DATA/"decision/zone_allocations.csv").query("method == 'M1matched'")
    for plan, policy in ((full,"full"),(reserve,"reserve")):
        selection = expected.query("policy == @policy").set_index("zone_id").reindex(zones.index)
        np.testing.assert_array_equal(plan,selection.new_quota)
    tables = []
    for name,plan in (("Original gated-network plan",original),("Forest plan, initial commitments locked",reserve),("Forest plan, full stock open",full)):
        ratios = [100*evaluate_quota(plan,*demand.matrices(zones,need),zones.priority)["worst_service"] for need in (base_needs, forest_needs)]
        tables.append([name,*ratios])
    service = pd.DataFrame(tables,columns=["fixed_plan","gated_demand_pct","forest_demand_pct"])
    np.testing.assert_array_equal(service.iloc[:,1:].round(2), [[22.52,2.01],[16.67,4.51],[7.60,5.68]])
    service.to_csv(out/"table_3_minimum_fulfillment.csv",index=False)
    late = pd.read_csv(source/"reference_exposure.csv").query("scenario == 'paired_update'")
    late = late.merge(grid[["grid_id","zone_id"]],on="grid_id",validate="one_to_one").groupby("zone_id")[["pop_positive","pop_unknown"]].sum()
    late_needs = demand.forecast(late.loc[zones.index].rename(columns={"pop_positive":"pop_candidate"}),rate)
    late_full, late_locked = optimize(late_needs), optimize(late_needs, locked)
    archive = pd.read_csv(DATA/"decision/reference_update.csv").set_index("zone_id").loc[zones.index]
    np.testing.assert_array_equal(archive[["initial_quota","committed","updated_quota","limited_quota"]],np.column_stack([original,locked,late_full,late_locked]))
    pd.DataFrame({"zone":zones.index,"baseline_central":base_needs[1],"forest_central":forest_needs[1],
                  "original":original,"committed":locked,"forest_locked":reserve,"forest_full":full,
                  "later_reference_locked":late_locked,"later_reference_full":late_full}).to_csv(out/"decision_scenarios.csv",index=False)
    assert (stock,locked.sum(),switch(full),switch(reserve),switch(late_full),switch(late_locked)) == (181,136,51,25,33,31)
    return dict(result, stock=stock, committed=int(locked.sum()),reserve=stock-int(locked.sum()),
                central_demand_gated=int(base_needs[1].sum()),central_demand_forest=int(forest_needs[1].sum()),
                central_demand_population_rate=int(demand.forecast(zones,poprate)[1].sum()),central_demand_observed_only=int(demand.forecast(zones,0)[1].sum()),
                baseline_extrapolated_share_pct=100*rate*zones.pop_unknown.sum()/(zones.pop_candidate.sum()+rate*zones.pop_unknown.sum()),
                classifier_switch_full=switch(full),classifier_switch_locked=switch(reserve),
                later_reference_full=switch(late_full),later_reference_locked=switch(late_locked))

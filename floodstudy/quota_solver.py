"""Single-period whole-package allocation; scenario rows and zone columns."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, eye, hstack, kron, vstack


def _counts(value, name):
    a = np.asarray(value, dtype=float)
    if np.any(~np.isfinite(a)) or np.any(a < 0) or np.any(a != np.floor(a)):
        raise ValueError(f"{name} must contain finite nonnegative integers")
    return a.astype(np.int64)


def _shares(weights, limits, budget, order):
    """Capped proportional shares, largest remainders, stable ID for ties."""
    target = min(budget, int(limits.sum()))
    shares = np.zeros(len(weights))
    remaining = float(target)
    active = limits > 0
    while remaining > 1e-10 and active.any():
        w = np.where(active, weights, 0.0)
        if w.sum() == 0:
            w = active.astype(float)
        proposed = remaining * w / w.sum()
        saturated = active & (proposed >= limits)
        if not saturated.any():
            shares[active] = proposed[active]
            break
        shares[saturated] = limits[saturated]
        remaining -= limits[saturated].sum()
        active[saturated] = False
    result = np.floor(shares).astype(int)
    ranks = sorted(order, key=lambda i: -(shares[i] - result[i]))
    eligible = [i for i in ranks if result[i] < limits[i]]
    result[eligible[:target - int(result.sum())]] += 1
    return result


def evaluate_quota(x, d, k, priority):
    """Evaluate fixed commitments under new evidence without releasing any packages."""
    x, d, k = (_counts(v, name) for v, name in ((x,"quota"), (d,"demand"), (k,"capacity")))
    p = np.asarray(priority, dtype=float)
    if d.ndim != 2 or min(d.shape) < 1 or k.shape != d.shape or x.shape != (d.shape[1],):
        raise ValueError("quota and scenario dimensions do not agree")
    if p.shape != x.shape or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("invalid priority vector")
    attainable = np.minimum(d, k)
    eligible = attainable > 0
    y = np.minimum(x, attainable)
    if (y > k).any() or (y > d).any():
        raise ArithmeticError("infeasible quota or arrival")
    loss = d-y
    ratios = y[eligible] / d[eligible]
    weighted = loss @ p
    return dict(quota=x.tolist(), arrival=y.tolist(),
                worst_service=float(ratios.min()) if ratios.size else None,
                priority_shortage=weighted.tolist(), worst_priority_shortage=float(weighted.max()),
                total_shortage=loss.sum(axis=1).tolist(),
                unreachable_demand=np.where(k == 0, d, 0).sum(axis=1).tolist(),
                mean_total_shortage=float(loss.sum(axis=1).mean()))


def solver(demand, capacity, budget, priority, population, central_demand, zone_ids=None, committed=None):
    """Return JSON-compatible policy quotas and scenario outcomes in input order."""
    d = _counts(demand, "demand")
    k = _counts(capacity, "capacity")
    if d.ndim != 2 or min(d.shape) < 1 or d.shape != k.shape:
        raise ValueError("demand and capacity must be matching nonempty matrices")
    budget_arr = _counts(budget, "budget")
    if budget_arr.ndim:
        raise ValueError("budget must be scalar")
    budget = int(budget_arr)
    s, n = d.shape
    def vector(values):
        a = np.asarray(values, dtype=float)
        if a.shape != (n,) or not np.isfinite(a).all() or (a < 0).any():
            raise ValueError("zone vectors must be finite, nonnegative and match demand")
        return a
    p, pop, central = map(vector, (priority, population, central_demand))
    ids = list(range(n)) if zone_ids is None else list(zone_ids)
    if len(ids) != n or len(set(ids)) != n:
        raise ValueError("zone IDs must be unique and match columns")
    order = sorted(range(n), key=ids.__getitem__)
    attainable = np.minimum(d, k)
    limits = attainable.max(axis=0)
    eligible = attainable > 0

    locked = np.zeros(n, dtype=int) if committed is None else _counts(committed, "committed")
    if locked.shape != (n,) or locked.sum() > budget:
        raise ValueError("commitments must match zones and fit the total budget")
    limits = np.maximum(limits, locked)

    def report(x):
        if (x < locked).any() or (x > limits).any() or x.sum() > budget:
            raise ArithmeticError("infeasible common allocation")
        return dict(evaluate_quota(x, d, k, p), unspent=int(budget-x.sum()))

    # Exact primary optimum must equal one of the finitely many feasible service fractions.
    # Binary search neighbouring feasible integers for each possible denominator.
    fairness_floor = np.zeros(n, dtype=int)
    best_num, best_den = 0, 1
    for den in np.unique(d[eligible]):
        lo, hi = 0, int(den)
        while lo < hi:
            mid = (lo + hi + 1)//2
            required = np.where(eligible, (d*mid + den-1)//den, 0)
            if (required <= attainable).all() and np.maximum(required.max(axis=0), locked).sum() <= budget:
                lo = mid
            else:
                hi = mid-1
        if lo*best_den > best_num*int(den):
            best_num, best_den = lo, int(den)
    fairness_floor = np.where(eligible, (d*best_num + best_den-1)//best_den, 0).max(axis=0)

    fairness_floor = np.maximum(fairness_floor, locked)

    # Variables [common integer x, scenario arrivals y, worst priority shortfall z].
    m = n+s*n+1
    stock = np.r_[np.ones(n), np.zeros(s*n+1)]
    coupling = hstack([-kron(np.ones((s, 1)), eye(n)), eye(s*n), csr_matrix((s*n, 1))])
    weighted = hstack([csr_matrix((s, n)), -kron(eye(s), p[None, :]), -np.ones((s, 1))])
    base = vstack([csr_matrix(stock[None, :]), coupling, weighted]).tocsr()
    constraints = [LinearConstraint(base, -np.inf, np.r_[budget, np.zeros(s*n), -(d@p)])]
    bounds = Bounds(np.r_[fairness_floor, np.zeros(s*n+1)], np.r_[limits, attainable.ravel(), np.inf])
    integer = np.r_[np.ones(n), np.zeros(s*n+1)]
    def optimize(c):
        r = milp(c, integrality=integer, bounds=bounds, constraints=constraints,
                 options={"mip_rel_gap": 0.0})
        if not r.success:
            raise RuntimeError(r.message)
        return r

    z = np.zeros(m)
    z[-1] = 1
    r = optimize(z)
    zstar = report(np.rint(r.x[:n]).astype(int))["worst_priority_shortage"]
    constraints.append(LinearConstraint(z, -np.inf, zstar+1e-8))
    arrival = np.r_[np.zeros(n), -np.ones(s*n), 0]
    r = optimize(arrival)
    best_arrivals = int(np.minimum(np.rint(r.x[:n]), attainable).sum())
    constraints.append(LinearConstraint(arrival, -np.inf, -best_arrivals))
    r = optimize(stock)
    used = int(np.rint(r.x[:n]).sum())
    constraints.append(LinearConstraint(stock, used, used))
    for i in order[:-1]:
        tie = np.zeros(m)
        tie[i] = -1
        r = optimize(tie)
        fixed = int(round(r.x[i]))
        constraints.append(LinearConstraint(tie, -fixed, -fixed))
    x = np.rint(r.x[:n]).astype(int)
    robust = report(x)
    if ((x < fairness_floor).any() or robust["worst_priority_shortage"] > zstar+1e-6
            or np.minimum(x, attainable).sum() != best_arrivals or x.sum() != used):
        raise ArithmeticError("lexicographic optimality verification failed")
    if committed is not None:
        return {"robust": robust}
    return {"robust": robust, "population": report(_shares(pop, limits, budget, order)),
            "central_demand": report(_shares(central, limits, budget, order))}

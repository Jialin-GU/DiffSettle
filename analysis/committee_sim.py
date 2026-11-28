"""E7 committee simulation (PREREG_ADDENDUM 4.3), numerical simulation only (CPU).

- Pool: the E2 recompute configurations ({A, B} x {fp16, bf16, fp32}).
- Committee of size m in {1, 3, 5, 7}, members drawn with replacement; compositions "uniform" (each
  member uniform over the pool) and "worst" (all members from the configuration with the largest
  honest error).
- Correlation: a configuration's recomputation of a given step is deterministic, so members sharing a
  configuration reuse the same residual (a committee is a multiset of configurations). Exact
  expectation over the multinomial distribution of multisets -- no Monte Carlo noise.
- Rules: "single" (one verifier, binary; m = 1), "median" (median residual vs tau_s; for odd m this
  equals the majority vote), "three_state" (median <= tau_s pass, >= 2 tau_s fail, otherwise grey:
  the reference configuration A_fp16 recomputes once and decides against tau_s).
- The same committee judges every step of a job. Job-level rates are given for a k-step audit with
  k steps drawn uniformly (k = T is the full audit).
- Outputs: honest false-slash rates (E2 honest trajectories), per-cheat miss rates (E2b), grey-zone
  rate, expected recomputations per audited step; percentile bootstrap CIs over jobs (prompt x seed).
"""
from __future__ import annotations

import math

import numpy as np

from . import stats as S
from .adapters import CONFIG_ORDER, REFERENCE_CONFIG, RSTAR_CONFIGS

M_GRID = (1, 3, 5, 7)
K_AUDIT = (1, 2, 4, 8)
RULES = ("single", "median", "three_state")


def compositions(V: int, m: int) -> list[tuple[np.ndarray, float]]:
    """All multisets of size m over V configurations as count vectors, with their probability when
    every member is drawn uniformly and independently (multinomial)."""
    out = []

    def rec(prefix, left, slots):
        if slots == 1:
            yield prefix + [left]
            return
        for i in range(left, -1, -1):
            yield from rec(prefix + [i], left - i, slots - 1)

    for c in rec([], m, V):
        coef = math.factorial(m) // math.prod(math.factorial(x) for x in c)
        out.append((np.array(c, dtype=int), coef / V ** m))
    return out


def multiset_median(sv: np.ndarray, order: np.ndarray, counts: np.ndarray, m: int) -> np.ndarray:
    """Median of the multiset {value_c repeated counts_c}; sv/order: values sorted along the last axis."""
    cs = np.cumsum(counts[order], axis=-1)
    take = lambda i: np.take_along_axis(sv, i[..., None], -1)[..., 0]  # noqa: E731
    if m % 2 == 1:
        return take(np.argmax(cs >= (m + 1) // 2, axis=-1))
    a, b = take(np.argmax(cs >= m // 2, axis=-1)), take(np.argmax(cs >= m // 2 + 1, axis=-1))
    with np.errstate(invalid="ignore"):
        return np.where(a == b, a, 0.5 * (a + b))


def decide(med: np.ndarray, ref: np.ndarray, tau: np.ndarray, rule: str) -> tuple[np.ndarray, np.ndarray]:
    """(fail, grey) boolean arrays for one committee composition."""
    if rule in ("single", "median"):
        return med > tau, np.zeros(med.shape, dtype=bool)
    if rule == "three_state":
        passed, failed = med <= tau, med >= 2.0 * tau
        grey = ~passed & ~failed
        return failed | (grey & (ref > tau)), grey
    raise ValueError(rule)


def _tensor(units: list[dict], key_fn, pool: list[str], T: int) -> tuple[np.ndarray, list, list]:
    """(n_traj, V, T) residual tensor over trajectories key_fn(u); trajectories missing any pool
    configuration or any step are dropped. Returns (X, traj keys, dropped keys)."""
    traj: dict = {}
    for u in units:
        if u["status"] != "ok" or u["verifier"] not in pool:
            continue
        d = traj.setdefault(key_fn(u), {})
        v = u["verifier"]
        d[v] = np.fmax(d[v], u["rel"]) if v in d else u["rel"].copy()
    keys, rows, dropped = [], [], []
    for k in sorted(traj, key=str):
        d = traj[k]
        if any(v not in d for v in pool) or any(np.isnan(d[v]).any() for v in pool):
            dropped.append(k)
            continue
        keys.append(k)
        rows.append(np.stack([d[v] for v in pool]))
    X = np.stack(rows) if rows else np.zeros((0, len(pool), T))
    return X, keys, dropped


def worst_config(X: np.ndarray, pool: list[str], tau: np.ndarray) -> tuple[str, dict]:
    """Configuration with the largest honest error: rank by p99, then max, then median of rel/tau."""
    rank = {}
    for i, c in enumerate(pool):
        r = (X[:, i, :] / tau).ravel()
        rank[c] = {"p99": S.safe_quantile(r, 0.99), "max": float(np.max(r)), "median": S.safe_quantile(r, 0.5)}
    w = max(pool, key=lambda c: (rank[c]["p99"], rank[c]["max"], rank[c]["median"]))
    return w, rank


def _p_caught(d: np.ndarray, T: int, k: int) -> np.ndarray:
    k = min(k, T)
    den = math.comb(T, k)
    return np.array([1.0 - math.comb(T - int(x), k) / den for x in d])


def _evaluate(X: np.ndarray, ref: np.ndarray, tau: np.ndarray, comps, m: int, rule: str, ks) -> dict:
    """Expected step-level fail / grey probabilities and job-level catch probabilities per trajectory."""
    n, V, T = X.shape
    Xt = np.moveaxis(X, 1, -1)  # (n, T, V)
    order = np.argsort(Xt, axis=-1, kind="stable")
    sv = np.take_along_axis(Xt, order, -1)
    fail_p = np.zeros((n, T))
    grey_p = np.zeros((n, T))
    caught = {k: np.zeros(n) for k in ks}
    grey_any = {k: np.zeros(n) for k in ks}  # P(at least one of k sampled steps goes to the reference)
    for counts, w in comps:
        med = multiset_median(sv, order, counts, m)
        fail, grey = decide(med, ref, tau, rule)
        fail_p += w * fail
        grey_p += w * grey
        d, g = fail.sum(axis=1), grey.sum(axis=1)
        for k in ks:
            caught[k] += w * _p_caught(d, T, k)
            grey_any[k] += w * _p_caught(g, T, k)
    return {"fail": fail_p, "grey": grey_p, "caught": caught, "grey_any": grey_any}


def _by_job(values: np.ndarray, jobs: list) -> tuple[np.ndarray, list]:
    """Average per-trajectory values within each job (prompt x seed), one value per job."""
    uniq = sorted(set(jobs), key=str)
    idx = {j: i for i, j in enumerate(uniq)}
    acc = np.zeros(len(uniq))
    cnt = np.zeros(len(uniq))
    for v, j in zip(values, jobs):
        acc[idx[j]] += v
        cnt[idx[j]] += 1
    return acc / np.maximum(cnt, 1), uniq


def _ci(per_job: np.ndarray, n_boot: int, seed: int) -> dict:
    b = S.bootstrap(per_job, "mean", n_boot=n_boot, seed=seed)
    return {"point": b["point"], "lo": b["lo"], "hi": b["hi"], "n_jobs": b["n"]}


def simulate(honest: list[dict], cheats: list[dict], tau, T: int, pool=None, reference: str = REFERENCE_CONFIG,
             honest_producers=RSTAR_CONFIGS, ms=M_GRID, ks=K_AUDIT, n_boot: int = 10000, seed: int = 4321) -> dict:
    tau = np.asarray(tau, dtype=np.float64)
    pool = list(pool) if pool else [c for c in CONFIG_ORDER if any(u["verifier"] == c for u in honest)]
    out = {"available": False, "pool": pool, "reference": reference, "T": T, "ms": list(ms), "ks": list(ks) + [T],
           "honest_producers": list(honest_producers) if honest_producers else "all", "notes": []}
    if reference not in pool:
        out["reason"] = f"reference configuration {reference} not in the pool"
        return out
    hp = set(honest_producers) if honest_producers else None
    H, hkeys, hdrop = _tensor([u for u in honest if hp is None or u["producer"] in hp],
                              lambda u: (u["producer"], u["job"]), pool, T)
    if H.shape[0] == 0:
        out["reason"] = "no complete honest trajectories (every pool configuration on every step)"
        return out
    ri = pool.index(reference)
    hjobs = [k[1] for k in hkeys]
    worst, rank = worst_config(H, pool, tau)
    cheat_t = {}
    for a in sorted({str(u["cheat"]) for u in cheats}):
        C, ckeys, cdrop = _tensor([u for u in cheats if str(u["cheat"]) == a], lambda u: u["job"], pool, T)
        if C.shape[0]:
            cheat_t[a] = (C, ckeys, cdrop)
    kk = list(ks) + [T]
    rows = []
    for comp in ("uniform", "worst"):
        for m in ms:
            if comp == "uniform":
                comps = compositions(len(pool), m)
            else:
                cnt = np.zeros(len(pool), dtype=int)
                cnt[pool.index(worst)] = m
                comps = [(cnt, 1.0)]
            for rule in RULES:
                if rule == "single" and m != 1:
                    continue
                ev = _evaluate(H, H[:, ri, :], tau, comps, m, rule, kk)
                step_fs, jobs_u = _by_job(ev["fail"].mean(axis=1), hjobs)
                grey_h, _ = _by_job(ev["grey"].mean(axis=1), hjobs)
                row = {"composition": comp, "m": m, "rule": rule,
                       "honest": {"step_false_slash": _ci(step_fs, n_boot, seed),
                                  "job_false_slash": {str(k): _ci(_by_job(ev["caught"][k], hjobs)[0], n_boot, seed)
                                                      for k in kk},
                                  "grey_rate": _ci(grey_h, n_boot, seed),
                                  "job_grey": {str(k): _ci(_by_job(ev["grey_any"][k], hjobs)[0], n_boot, seed)
                                               for k in kk},
                                  "recomputations_per_step": (1.0 if rule == "single" else
                                                              m + (float(ev["grey"].mean()) if rule == "three_state" else 0.0))},
                       "cheats": {}}
                for a, (C, ckeys, _) in cheat_t.items():
                    ec = _evaluate(C, C[:, ri, :], tau, comps, m, rule, kk)
                    cj = list(ckeys)
                    row["cheats"][a] = {
                        "step_miss": _ci(_by_job(1.0 - ec["fail"].mean(axis=1), cj)[0], n_boot, seed),
                        "job_miss": {str(k): _ci(_by_job(1.0 - ec["caught"][k], cj)[0], n_boot, seed) for k in kk},
                        "grey_rate": _ci(_by_job(ec["grey"].mean(axis=1), cj)[0], n_boot, seed),
                        "recomputations_per_step": (1.0 if rule == "single" else
                                                    m + (float(ec["grey"].mean()) if rule == "three_state" else 0.0))}
                rows.append(row)
    out.update(available=True, worst_config=worst, worst_rank=rank, n_honest_traj=int(H.shape[0]),
               n_honest_jobs=len(set(hjobs)), dropped_honest=[list(map(str, k)) for k in hdrop],
               cheats={a: {"n_traj": int(v[0].shape[0]), "dropped": [str(k) for k in v[2]]} for a, v in cheat_t.items()},
               rows=rows)
    if hdrop:
        out["notes"].append(f"{len(hdrop)} honest trajectories dropped (missing a pool configuration or step)")
    return out


def analyze_committee(e2: dict, tau, T: int, n_boot: int = 10000) -> dict:
    """Primary run on R*-tier honest producers, plus a sensitivity run on all six producers."""
    if tau is None:
        return {"available": False, "reason": "no tau table for this model"}
    prim = simulate(e2["honest"], e2["cheats"], tau, T, n_boot=n_boot)
    sens = simulate(e2["honest"], [], tau, T, honest_producers=None, n_boot=n_boot)
    prim["all_producers"] = {k: sens.get(k) for k in ("available", "worst_config", "n_honest_traj", "rows", "reason")}
    return prim

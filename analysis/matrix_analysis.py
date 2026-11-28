"""E2 / E2b (PREREG_ADDENDUM section 2): precision acceptance matrix and verdict split (report only).

Per (producer, verifier) configuration pair: max / p99 / median of rel_eps and of rel_eps / tau_s,
job-level acceptance under a full-step audit (all T steps <= tau_s), verdict-split rates between
verifier configurations on the same trajectory step, and per-configuration step-level detection of
the E2b cheat trajectories. tau_s is the E3 table (SD1.5 R* only); for a model without a tau table only
the raw residual statistics are reported. Non-finite residuals are +inf: a rejection for honest
trajectories, a detection for cheats (GATE.md section 6), always also counted separately.
"""
from __future__ import annotations

import itertools

import numpy as np

from . import stats as S
from .adapters import CONFIG_ORDER, RSTAR_CONFIGS

RSTAR_CROSS_PAIRS = (("A_fp16", "B_fp16"), ("B_fp16", "A_fp16"))


def _order(configs) -> list[str]:
    known = [c for c in CONFIG_ORDER if c in configs]
    return known + sorted(c for c in configs if c not in CONFIG_ORDER)


def _stack(units: list[dict], key_fn) -> dict:
    """{key: {job: rel}} with duplicates merged by fmax (conservative)."""
    out: dict = {}
    for u in units:
        if u["status"] != "ok":
            continue
        d = out.setdefault(key_fn(u), {})
        j = u["job"]
        d[j] = np.fmax(d[j], u["rel"]) if j in d else u["rel"].copy()
    return out


def job_verdicts(R: np.ndarray, tau: np.ndarray) -> dict:
    """Full-step audit per job: rejected if any step > tau; accepted if complete and none exceed."""
    exc = R > tau
    rejected = exc.any(axis=1)
    complete = ~np.isnan(R).any(axis=1)
    accepted = complete & ~rejected
    return {"n_eval": int((accepted | rejected).sum()), "accepted": int(accepted.sum()), "rejected": int(rejected.sum()),
            "incomplete": int((~complete & ~rejected).sum())}


def pair_stats(units: list[dict], tau=None) -> list[dict]:
    tau = None if tau is None else np.asarray(tau, dtype=np.float64)
    by_pair = _stack(units, lambda u: (u["producer"], u["verifier"]))
    prods = _order({p for p, _ in by_pair})
    vers = _order({v for _, v in by_pair})
    rows = []
    for p in prods:
        for v in vers:
            jobs = by_pair.get((p, v))
            if not jobs:
                continue
            R = np.vstack([jobs[j] for j in sorted(jobs, key=str)])
            row = {"producer": p, "verifier": v, "n_jobs": int(R.shape[0]), "raw": S.describe(R.ravel()),
                   "n_nonfinite": int(np.isinf(R).sum()), "same_machine": p.split("_")[0] == v.split("_")[0],
                   "involves_bf16": "bf16" in p or "bf16" in v}
            if tau is not None:
                row["ratio"] = S.describe((R / tau).ravel())
                jv = job_verdicts(R, tau)
                row["acceptance"] = {**jv, **(S.rate_summary(jv["accepted"], jv["n_eval"]) if jv["n_eval"] else {})}
            rows.append(row)
    return rows


def verdict_split(units: list[dict], tau) -> dict:
    """Share of (trajectory, step) cells on which two verifier configs disagree (one accepts, one rejects)."""
    tau = np.asarray(tau, dtype=np.float64)
    traj: dict = {}  # {(producer, job): {verifier: rel}}
    for u in units:
        if u["status"] != "ok":
            continue
        d = traj.setdefault((u["producer"], u["job"]), {})
        v = u["verifier"]
        d[v] = np.fmax(d[v], u["rel"]) if v in d else u["rel"].copy()
    vers = _order({v for d in traj.values() for v in d})
    counts = {pair: [0, 0] for pair in itertools.combinations(vers, 2)}  # [splits, comparisons]
    per_producer: dict = {}
    any_split, any_cells = 0, 0
    for (p, _j), d in traj.items():
        acc = {v: np.where(np.isnan(r), np.nan, (r <= tau).astype(float)) for v, r in d.items()}
        pp = per_producer.setdefault(p, [0, 0])
        for v1, v2 in itertools.combinations([v for v in vers if v in acc], 2):
            a, b = acc[v1], acc[v2]
            ok = ~np.isnan(a) & ~np.isnan(b)
            sp = int((a[ok] != b[ok]).sum())
            counts[(v1, v2)][0] += sp
            counts[(v1, v2)][1] += int(ok.sum())
            pp[0] += sp
            pp[1] += int(ok.sum())
        M = np.vstack([acc[v] for v in vers if v in acc])
        if M.shape[0] >= 2:
            valid = (~np.isnan(M)).sum(axis=0) >= 2
            mn, mx = np.nanmin(np.where(np.isnan(M), np.inf, M), axis=0), np.nanmax(np.where(np.isnan(M), -np.inf, M), axis=0)
            any_split += int(((mn != mx) & valid).sum())
            any_cells += int(valid.sum())
    tot_s = sum(c[0] for c in counts.values())
    tot_n = sum(c[1] for c in counts.values())
    return {"pairwise": [{"v1": a, "v2": b, "splits": c[0], "comparisons": c[1],
                          "rate": (c[0] / c[1]) if c[1] else None} for (a, b), c in counts.items()],
            "per_producer": {p: {"splits": c[0], "comparisons": c[1], "rate": (c[0] / c[1]) if c[1] else None}
                             for p, c in per_producer.items()},
            "overall": {"splits": tot_s, "comparisons": tot_n, "rate": (tot_s / tot_n) if tot_n else None},
            "any_disagreement": {"cells": any_cells, "split_cells": any_split,
                                 "rate": (any_split / any_cells) if any_cells else None}}


def cheat_detection(cheats: list[dict], tau, T: int) -> list[dict]:
    """Per (cheat, verifier config): step-level detection rate, per-step-index rates, d per job."""
    tau = np.asarray(tau, dtype=np.float64)
    by = _stack(cheats, lambda u: (str(u["cheat"]), u["verifier"]))
    rows = []
    for (a, v) in sorted(by, key=lambda k: (k[0], CONFIG_ORDER.index(k[1]) if k[1] in CONFIG_ORDER else 99)):
        jobs = by[(a, v)]
        R = np.vstack([jobs[j] for j in sorted(jobs, key=str)])
        valid = ~np.isnan(R)
        det = (R > tau) & valid
        complete = valid.all(axis=1)
        d = det.sum(axis=1)
        per_step = [float(det[:, s].sum() / valid[:, s].sum()) if valid[:, s].any() else None for s in range(T)]
        rows.append({"cheat": a, "verifier": v, "n_jobs": int(R.shape[0]), "n_cells": int(valid.sum()),
                     "detected_cells": int(det.sum()), "step_rate": float(det.sum() / valid.sum()) if valid.any() else None,
                     "nonfinite_detected": int(np.isinf(R).sum()), "per_step_rate": per_step,
                     "d_per_job": [int(x) for x in d[complete]], "job_full_audit_detected": int((d[complete] > 0).sum()),
                     "n_complete_jobs": int(complete.sum()), "raw": S.describe(R.ravel()),
                     "ratio": S.describe((R / tau).ravel())})
    return rows


def bf16_statement(rows: list[dict]) -> dict:
    """PREREG 2: a bf16 pair whose acceptance is below the main-tier level does not support the guarantee.
    Main-tier level := min job-level acceptance over the R* cross-machine pairs (A_fp16<->B_fp16)."""
    acc = {(r["producer"], r["verifier"]): r["acceptance"]["rate"] for r in rows
           if r.get("acceptance") and r["acceptance"].get("rate") is not None}
    main = [acc[p] for p in RSTAR_CROSS_PAIRS if p in acc]
    if not main:
        return {"evaluable": False, "reason": "no R* cross-machine pair with an acceptance rate"}
    level = min(main)
    fails = [{"producer": p, "verifier": v, "acceptance": a} for (p, v), a in acc.items()
             if ("bf16" in p or "bf16" in v) and a < level]
    n_bf16 = sum(1 for (p, v) in acc if "bf16" in p or "bf16" in v)
    return {"evaluable": True, "main_level": level, "n_bf16_pairs": n_bf16, "failing_pairs": fails,
            "supported": len(fails) == 0 and n_bf16 > 0,
            "statement": ("bf16 tier does not support the detection guarantee for this model/hardware combination"
                          if fails else "all bf16 pairs reach the main-tier acceptance level")}


def analyze_e2(e2: dict, tau=None, T: int = 30) -> dict:
    honest, cheats = e2["honest"], e2["cheats"]
    out = {"model": e2["model"], "available": bool(honest or cheats), "has_tau": tau is not None,
           "n_honest_units": len(honest), "n_cheat_units": len(cheats),
           "jobs": sorted({u["job"] for u in honest}, key=str), "notes": list(e2.get("notes", []))}
    if not out["available"]:
        out["reason"] = "no E2 units"
        return out
    out["pairs"] = pair_stats(honest, tau)
    if tau is None:
        out["notes"].append("no tau table for this model: ratio, acceptance, split and detection not defined")
        out["cheat_raw"] = [{"cheat": r["cheat"], "verifier": r["verifier"], "raw": r["raw"]}
                            for r in cheat_detection(cheats, np.full(T, np.inf), T)] if cheats else []
        return out
    out["split"] = verdict_split(honest, tau)
    out["rstar_split"] = verdict_split([u for u in honest if u["verifier"] in RSTAR_CONFIGS], tau)
    out["bf16"] = bf16_statement(out["pairs"])
    out["cheats"] = cheat_detection(cheats, tau, T) if cheats else []
    return out

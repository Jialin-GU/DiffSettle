"""E3 (PREREG_ADDENDUM section 1): tolerance calibration and the false-slash upper bound.

- Calibration (jobs 101-140): M_s = max over both cross directions (A>B, B>A) of rel_eps at step s;
  tau_s = c * M_s with c = 3 (primary) and c = 2 (sensitivity, report only).
- The tau table is frozen before the test set; its digest is recorded (tau_table.json "sha256" and/or
  a tau_table.sha256 sidecar) and checked here against the recorded table and a recomputation.
- Test (jobs 141-440): a job is a false slash if any step in either cross direction has rel_eps > tau_s
  (strictest reading = full-step audit). Non-finite residuals count as exceedances (GATE.md 6).
- Report count, rate, exact one-sided 95% upper bound f_U and two-sided interval; exceedances by
  direction and by step; the same-machine noise floor; the VAE decode check (tau_img = 3 x calib max).
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from . import stats as S
from .adapters import E3_TEST_JOBS, _model_key, machine_of, to_float

TAU_SCHEMA = "vgen.tau_table/1"
TAU_DOMAIN = b"VGEN-tau|v1|"
CROSS_DIRECTIONS = ("A>B", "B>A")
SELF_DIRECTIONS = ("A>A", "B>B")


def recorded_list(raw: dict, key: str) -> list[float]:
    """A per-step list from a recorded tau table; null / non-finite entries become +inf (W2 writes null)."""
    alias = {"M": ("M", "M_s"), "tau": ("tau",), "tau_c2": ("tau_c2",)}[key]
    vals = next((raw[k] for k in alias if isinstance(raw.get(k), list)), [])
    out = []
    for v in vals:
        f = to_float(v)
        out.append(f if math.isfinite(f) else math.inf)
    return out


def direction(u: dict) -> str:
    return f"{machine_of(u['producer'])}>{machine_of(u['verifier'])}"


# ----------------------------------------------------------------------------------------------
# tau table: canonical digest (shared with the runner, see SCHEMAS.md)
# ----------------------------------------------------------------------------------------------
def tau_payload(model: str, tier: str, c: float, tau) -> dict:
    tau = [float(x) for x in tau]
    return {"schema": TAU_SCHEMA, "model": str(model), "tier": str(tier), "c": float(c), "T": len(tau), "tau": tau}


def tau_digest(model: str, tier: str, c: float, tau) -> str:
    """SHA-256 over b'VGEN-tau|v1|' + canonical JSON (sorted keys, compact, float64 repr)."""
    blob = json.dumps(tau_payload(model, tier, c, tau), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(TAU_DOMAIN + blob.encode("utf-8")).hexdigest()


def make_tau_table(model: str, M, c: float = 3.0, tier: str = "R*", calib_jobs=None) -> dict:
    """The tau table as the runner should write it (tau_table.json), digest included."""
    tau = [float(c) * float(m) for m in M]
    t = {**tau_payload(model, tier, c, tau), "M": [float(m) for m in M]}
    if calib_jobs is not None:
        t["calib_jobs"] = [int(j) for j in calib_jobs]
    t["sha256"] = tau_digest(model, tier, c, tau)
    return t


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def collect(units: list[dict], split: str, directions) -> tuple[dict, list[str]]:
    """{(job, direction): rel array}. Duplicate units are merged with fmax (conservative)."""
    out, notes = {}, []
    for u in units:
        if u["split"] != split or u["status"] != "ok":
            continue
        d = direction(u)
        if d not in directions:
            continue
        key = (u["job"], d)
        if key in out:
            notes.append(f"duplicate unit {key} merged (max per step)")
            out[key] = np.fmax(out[key], u["rel"])
        else:
            out[key] = u["rel"].copy()
    return out, notes


def calibrate(units: list[dict], T: int, c: float = 3.0) -> dict:
    data, notes = collect(units, "calib", CROSS_DIRECTIONS)
    jobs = sorted({j for j, _ in data})
    if not data:
        return {"ok": False, "reason": "no calibration units", "n_jobs": 0, "notes": notes}
    R = np.vstack([data[k] for k in sorted(data)])  # (n_units, T)
    n_per_step = (~np.isnan(R)).sum(axis=0)
    M = np.full(T, np.nan)
    for s in range(T):
        col = R[:, s][~np.isnan(R[:, s])]
        if col.size:
            M[s] = col.max()
    nonfinite = int(np.isinf(R).sum())
    complete_jobs = [j for j in jobs if all((j, d) in data and not np.isnan(data[(j, d)]).any()
                                            for d in CROSS_DIRECTIONS)]
    ok = bool(np.all(np.isfinite(M)))
    reason = None
    if nonfinite:
        reason = "non-finite residual in calibration set (GATE.md 6: infinite error) -> tau is infinite"
    elif not ok:
        reason = "some step has no calibration data"
    return {"ok": ok, "reason": reason, "c": float(c), "M": M.tolist(), "tau": (float(c) * M).tolist(),
            "n_jobs": len(jobs), "n_complete_jobs": len(complete_jobs), "jobs": jobs,
            "n_per_step": n_per_step.tolist(), "n_nonfinite": nonfinite, "notes": notes}


def check_tau(e3: dict, recomputed: dict, model: str, tier: str = "R*", c: float = 3.0) -> dict:
    """Compare the recorded (frozen) tau table with its digest and with the recomputation."""
    raw = e3.get("tau_raw")
    out = {"recorded": raw is not None, "path": e3.get("tau_path"), "status": None, "issues": []}
    if raw is None:
        out.update(status="missing", digest=tau_digest(model, tier, c, recomputed["tau"]) if recomputed.get("ok")
                   else None)
        out["issues"].append("no tau_table.json: the pre-test freeze cannot be verified; using the recomputed table")
        return out
    tau_rec = recorded_list(raw, "tau")
    c_rec = float(raw.get("c", raw.get("c_main", c)))
    mk = _model_key(raw.get("model")) or model
    digest = tau_digest(mk, raw.get("tier", tier), c_rec, [t if math.isfinite(t) else 1e308 for t in tau_rec])
    file_sha = hashlib.sha256(e3["tau_bytes"]).hexdigest() if e3.get("tau_bytes") else None
    out.update(digest=digest, file_sha256=file_sha, c=c_rec, model=mk, tier=raw.get("tier"), schema=raw.get("schema"))
    emb = raw.get("sha256")
    out["embedded_hash"] = None if emb is None else ("ok" if str(emb).lower() == digest else "mismatch")
    side = e3.get("tau_sidecar")
    if side is not None:
        out["sidecar_hash"] = "ok" if side == file_sha else "mismatch"
    else:
        out["sidecar_hash"] = None
    accepted_refs = {digest} | ({file_sha} if file_sha else set())  # W4 canonical digest or W2 file hash
    if out["embedded_hash"] is None and out["sidecar_hash"] is None:
        out["issues"].append("tau table carries no recorded hash")
    if out["embedded_hash"] == "mismatch":
        out["issues"].append("embedded sha256 does not match the canonical digest of the recorded table")
    if out["sidecar_hash"] == "mismatch":
        out["issues"].append("tau_table.sha256 does not match the file bytes")
    if abs(c_rec - c) > 0:
        out["issues"].append(f"recorded c = {c_rec}, preregistered c = {c}")
    if recomputed.get("ok") and len(tau_rec) == len(recomputed["tau"]):
        a, b = np.array(tau_rec), np.array(recomputed["tau"])
        rel = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))
        out["max_rel_diff_vs_recomputed"] = rel
        if rel > 1e-9:
            out["issues"].append(f"recorded tau differs from the recomputation (max rel diff {rel:.3g})")
    else:
        out["issues"].append("recorded tau could not be compared with a valid recomputation")
    # every test unit should reference the frozen digest
    refs = [u.get("tau_sha256") for u in e3["units"] if u["split"] == "test"]
    out["test_units_hash"] = {"match": sum(1 for r in refs if r and str(r).lower() in accepted_refs),
                              "mismatch": sum(1 for r in refs if r and str(r).lower() not in accepted_refs),
                              "absent": sum(1 for r in refs if not r)}
    if raw.get("tau_img") is not None:
        out["recorded_tau_img"] = float(raw["tau_img"])
    if out["test_units_hash"]["mismatch"]:
        out["issues"].append(f"{out['test_units_hash']['mismatch']} test units reference another tau digest")
    out["status"] = "ok" if not out["issues"] else "problem"
    return out


def job_failures(units: list[dict], tau, T: int, split: str = "test", expected_jobs=None) -> dict:
    """Job-level false-slash events (any step, either cross direction, rel_eps > tau_s)."""
    tau = np.asarray(tau, dtype=np.float64)
    data, notes = collect(units, split, CROSS_DIRECTIONS)
    jobs = sorted({j for j, _ in data}, key=lambda j: (str(type(j)), j))
    per_dir_jobs = {d: 0 for d in CROSS_DIRECTIONS}
    per_dir_exc = {d: 0 for d in CROSS_DIRECTIONS}
    per_step = np.zeros(T, dtype=int)
    per_step_dir = {d: np.zeros(T, dtype=int) for d in CROSS_DIRECTIONS}
    failed, incomplete, n_eval, nonfinite_jobs = [], [], 0, []
    max_ratio, ratios = 0.0, []
    for j in jobs:
        fail, complete, events = False, True, []
        for d in CROSS_DIRECTIONS:
            r = data.get((j, d))
            if r is None:
                complete = False
                continue
            if np.isnan(r).any():
                complete = False
            exc = r > tau  # NaN -> False, +inf -> True
            if np.isinf(r).any():
                nonfinite_jobs.append(j)
            if exc.any():
                fail = True
                per_dir_jobs[d] += 1
                per_dir_exc[d] += int(exc.sum())
                per_step += exc
                per_step_dir[d] += exc
                for s in np.flatnonzero(exc):
                    events.append({"direction": d, "step": int(s + 1), "rel_eps": float(r[s]), "tau": float(tau[s]),
                                   "ratio": float(r[s] / tau[s]) if tau[s] > 0 else math.inf})
            fin = r[np.isfinite(r)]
            if fin.size:
                rr = fin / tau[np.isfinite(r)]
                ratios.append(rr)
                max_ratio = max(max_ratio, float(rr.max()))
        if fail:
            failed.append({"job": j, "events": events})
        if fail or complete:
            n_eval += 1
        else:
            incomplete.append(j)
    allr = np.concatenate(ratios) if ratios else np.array([])
    x = len(failed)
    exp = list(expected_jobs) if expected_jobs is not None else None
    missing = sorted(set(exp) - set(jobs)) if exp is not None else []
    return {"n_jobs_seen": len(jobs), "n_eval": n_eval, "n_incomplete": len(incomplete), "incomplete_jobs": incomplete,
            "n_expected": len(exp) if exp is not None else None, "missing_jobs": missing,
            "failures": x, "failed_jobs": failed,
            "rate": S.rate_summary(x, n_eval) if n_eval > 0 else None,
            "per_direction": {d: {"jobs_failed": per_dir_jobs[d], "exceedances": per_dir_exc[d]} for d in CROSS_DIRECTIONS},
            "per_step_exceedances": per_step.tolist(),
            "per_step_exceedances_by_direction": {d: v.tolist() for d, v in per_step_dir.items()},
            "nonfinite_jobs": sorted(set(nonfinite_jobs), key=str),
            "max_ratio_finite": max_ratio if allr.size else None,
            "p99_ratio_finite": S.safe_quantile(allr, 0.99) if allr.size else None,
            "notes": notes}


def step_profiles(units: list[dict], T: int, split: str, directions) -> dict:
    """Per-step median / max of rel_eps over jobs and the given directions (figure data)."""
    data, _ = collect(units, split, directions)
    if not data:
        return {"n": 0}
    R = np.vstack(list(data.values()))
    med = [S.safe_quantile(R[:, s], 0.5) for s in range(T)]
    mx = [float(np.nanmax(R[:, s])) if (~np.isnan(R[:, s])).any() else None for s in range(T)]
    return {"n": int(R.shape[0]), "median": med, "max": mx, "describe": S.describe(R.ravel())}


def vae_check(records: list[dict], factor: float = 3.0, alpha: float = 0.05) -> dict:
    """tau_img = factor x max calibration 8x8 local_max; job exceeds if any of its records exceeds."""
    cal = [r for r in records if r["split"] == "calib" and r["status"] == "ok"]
    tst = [r for r in records if r["split"] == "test" and r["status"] == "ok"]
    if not cal:
        return {"available": False, "reason": "no calibration VAE records"}
    cal_vals = S.finite_or_inf([r["local_max"] for r in cal])
    tau_img = float(factor) * float(cal_vals.max())
    by_job: dict = {}
    for r in tst:
        v = r["local_max"]
        by_job.setdefault(r["job"], []).append(math.inf if not math.isfinite(v) else v)
    exceed = sorted([j for j, vs in by_job.items() if max(vs) > tau_img], key=str)
    by_source: dict = {}
    for r in tst:
        src = str(r.get("source"))
        e = by_source.setdefault(src, {"n": 0, "exceed": 0})
        e["n"] += 1
        v = r["local_max"]
        e["exceed"] += int((math.inf if not math.isfinite(v) else v) > tau_img)
    n = len(by_job)
    return {"available": True, "factor": float(factor), "calib_max": float(cal_vals.max()), "tau_img": tau_img,
            "n_calib_records": len(cal), "n_test_jobs": n, "exceed_jobs": exceed,
            "rate": S.rate_summary(len(exceed), n, alpha) if n else None,
            "test_describe": S.describe([v for vs in by_job.values() for v in vs]), "by_source": by_source}


def pair_profiles(pairs: list[dict]) -> dict:
    """A-vs-B full-trajectory divergence rel_l2(x_s^A, x_s^B) per state (single-step vs rerun figure)."""
    rows = [p["rel_x"] for p in pairs if p.get("rel_x")]
    if not rows:
        return {"n": 0}
    L = max(len(r) for r in rows)
    R = np.full((len(rows), L), np.nan)
    for i, r in enumerate(rows):
        R[i, :len(r)] = S.finite_or_inf(r)
    return {"n": len(rows), "median": [S.safe_quantile(R[:, s], 0.5) for s in range(L)],
            "max": [float(np.nanmax(R[:, s])) for s in range(L)]}


# ----------------------------------------------------------------------------------------------
def analyze_e3(e3: dict, T: int = 30, c: float = 3.0, c_sens: float = 2.0, alpha: float = 0.05,
               tier: str = "R*", img_factor: float = 3.0) -> dict:
    model = e3["model"]
    units = e3["units"]
    if not units:
        return {"available": False, "model": model, "reason": "no E3 units"}
    cal = calibrate(units, T, c)
    chk = check_tau(e3, cal, model, tier, c)
    if e3.get("tau_raw") is not None and len(e3["tau_raw"].get("tau", [])) == T:
        tau_used = recorded_list(e3["tau_raw"], "tau")
        M_used = recorded_list(e3["tau_raw"], "M") or [t / c for t in tau_used]
        tau_source = "recorded tau_table.json"
    else:
        tau_used, M_used, tau_source = cal.get("tau"), cal.get("M"), "recomputed from calibration units"
    if tau_used is None:
        return {"available": False, "model": model, "reason": cal.get("reason"), "calibration": cal}
    valid = bool(np.all(np.isfinite(tau_used))) and cal.get("n_nonfinite", 0) == 0
    expected = list(E3_TEST_JOBS)
    if not any(isinstance(u["job"], int) and u["job"] in E3_TEST_JOBS for u in units if u["split"] == "test"):
        expected = None  # job ids are not prompt numbers: cannot list missing jobs
    primary = job_failures(units, tau_used, T, "test", expected)
    tau2 = [float(c_sens) * m for m in M_used]
    sens = job_failures(units, tau2, T, "test", expected)
    calib_cross = job_failures(units, tau_used, T, "calib")  # in-sample sanity: should be 0 by construction
    out = {
        "available": True, "model": model, "tier": tier, "T": T, "alpha": alpha,
        "calibration": cal, "tau_check": chk, "tau_source": tau_source, "tau": tau_used, "M": M_used,
        "c": c, "c_sens": c_sens, "tau_sens": tau2, "valid": valid,
        "invalid_reason": None if valid else (cal.get("reason") or "non-finite tau"),
        "primary": primary, "sensitivity": sens, "calib_in_sample_failures": calib_cross["failures"],
        "profiles": {"test_cross": step_profiles(units, T, "test", CROSS_DIRECTIONS),
                     "calib_cross": step_profiles(units, T, "calib", CROSS_DIRECTIONS),
                     "calib_self": step_profiles(units, T, "calib", SELF_DIRECTIONS),
                     "test_self": step_profiles(units, T, "test", SELF_DIRECTIONS)},
        "vae": vae_check(e3.get("vae", []), img_factor, alpha),
        "pairs": pair_profiles(e3.get("pairs", [])),
        "notes": list(e3.get("notes", [])) + cal.get("notes", []),
    }
    if primary["rate"] is not None:
        out["f_hat"] = primary["rate"]["rate"]
        out["f_U"] = primary["rate"]["upper"]
    return out

"""E7 (PREREG_ADDENDUM 4.1-4.2): detection probability, net savings and the feasible bond interval.

Joint family (PREREG 4.2): {f_U} + {p_{a,L} per strategy and recompute direction} + {S_{a,U} per compute-saving
strategy}, K members, each at level alpha / K (alpha = 0.05).

Inputs
- f_U: exact Clopper-Pearson upper bound of the E3 job-level false-slash rate, recomputed at alpha / K
  (not E3's own 95% bound).
- d_{a,j}: rejectable steps of cheat job j under strategy a = #{s : rel_eps_s > tau_s} (E3 tau table),
  from the GATE cheat units (verifier on machine A, R config) and, where available, the E2b units
  re-checked on machine B (B_fp16). Non-finite residuals count as rejectable (GATE.md 6).
- p_{a,j}(k) = 1 - C(T - d, k) / C(T, k); p_{a,L}(k) = conservative (type-1) quantile over jobs at alpha / K,
  the minimum over the available directions (the family always counts 2 directions).
- S_a = 1 - C_a / C_job from E0 smoke timing (s_per_cfg_median x CFG calls per job), a single measurement
  without CI, so S_{a,U} = S_a. Fake int8 and all content-manipulation strategies have S_a = 0 by definition.

Feasibility (primary, per-job probabilities on both sides; money in units of C_job):
    max_a [ S_{a,U} / (q p_{a,L} - q f_U) - P ]_+  <=  B  <=  L_H / (q f_U) - P,   with p_{a,L} > f_U
for every compute-saving strategy a with S_{a,U} > 0. Content strategies instead get the bond needed to
deter an external gain G: B >= G / (q p_{a,L} - q f_U) - P. The earlier draft that used the unscaled f_U
is kept only as an appendix sensitivity ("grid_literal").
"""
from __future__ import annotations

import math
import re

import numpy as np

from . import stats as S

K_GRID = (1, 2, 4, 8)
Q_GRID = (0.01, 0.05, 0.1, 0.2, 1.0)
P_GRID = (0.0, 1.0)
LH_GRID = (0.01, 0.1)
G_EXAMPLES = (1.0, 10.0, 100.0)  # illustrative external gains (not preregistered)
N_DIRECTIONS = 2  # PREREG 4.2: "两个复算方向"

# (regex on the strategy key, category, note)
STRATEGY_RULES = (
    (r"^skip", "saving", "skips network evaluations (reuses eps on even steps)"),
    (r"^distill", "saving", "distilled small model (fewer FLOPs per step)"),
    (r"^(fake_)?int8", "fake", "fake int8 weight quantization: no real speed-up, S_a = 0"),
    (r"^S\d+$", "content", "fine-tuned model swap: same cost, content change, S_a = 0"),
    (r"^(lcm_)?lora", "content", "LoRA / LCM-LoRA at full step count, S_a = 0"),
    (r"^synlora", "content", "synthetic low-rank perturbation probe, S_a = 0"),
    (r"^prompt", "content", "prompt swap, S_a = 0"),
    (r"^cfg", "content", "changed CFG scale (both branches still computed), S_a = 0"),
)
E2B_ALIASES = {"s1": "S1", "swap": "S1", "swap_s1": "S1", "dreamshaper-8": "S1", "lcm": "lcm_lora_0.5",
               "lcm_lora": "lcm_lora_0.5", "lcm0.5": "lcm_lora_0.5", "lcm_0.5": "lcm_lora_0.5",
               "skip": "skip_even", "skipstep": "skip_even", "skip_step": "skip_even", "fake_int8": "int8"}


def strategy_key(name: str) -> str:
    """'S1:Lykon/dreamshaper-8' -> 'S1'; 'distilled:nota-ai/bk-sdm-small' -> 'distilled'; aliases applied."""
    k = str(name).split(":")[0].strip()
    return E2B_ALIASES.get(k.lower(), k)


def classify(name: str) -> dict:
    key = strategy_key(name)
    for pat, cat, note in STRATEGY_RULES:
        if re.search(pat, key, flags=re.IGNORECASE):
            return {"key": key, "category": cat, "saves_compute": cat == "saving", "note": note}
    return {"key": key, "category": "unknown", "saves_compute": None, "note": "not classified: excluded"}


# ----------------------------------------------------------------------------------------------
# Detection
# ----------------------------------------------------------------------------------------------
def p_detect(T: int, d, k: int):
    """Hypergeometric catch probability of a k-step audit when d of T steps are rejectable."""
    k = min(int(k), int(T))
    den = math.comb(int(T), k)

    def one(dd: int) -> float:
        dd = int(dd)
        if not 0 <= dd <= T:
            raise ValueError(f"d must be in [0, {T}], got {dd}")
        return 1.0 - math.comb(int(T) - dd, k) / den

    if np.ndim(d) == 0:
        return one(d)
    return np.array([one(x) for x in np.asarray(d).ravel()]).reshape(np.shape(d))


def rejectable_steps(units: list[dict], tau, T: int) -> dict:
    """{strategy key: {"d": [...], "n_incomplete": n, "nonfinite": n, "names": [...]}}.
    Missing steps of an incomplete job are counted as not rejectable (conservative)."""
    tau = np.asarray(tau, dtype=np.float64)
    out: dict = {}
    for u in units:
        if u.get("status", "ok") != "ok":
            continue
        key = strategy_key(u["cheat"])
        e = out.setdefault(key, {"d_by_job": {}, "n_incomplete": 0, "nonfinite": 0, "names": set()})
        e["names"].add(str(u["cheat"]))
        r = u["rel"]
        d = int(((r > tau) & ~np.isnan(r)).sum())
        if np.isnan(r).any():
            e["n_incomplete"] += 1
        e["nonfinite"] += int(np.isinf(r).sum())
        j = u["job"]
        e["d_by_job"][j] = max(d, e["d_by_job"].get(j, 0))
    for e in out.values():
        jobs = sorted(e["d_by_job"], key=str)
        e["jobs"] = jobs
        e["d"] = [e["d_by_job"][j] for j in jobs]
        e["names"] = sorted(e["names"])
        del e["d_by_job"]
    return out


def detection_summary(by_dir: dict, T: int, level: float, ks=K_GRID) -> dict:
    """by_dir: {direction: rejectable_steps(...)} -> per strategy p_L(k) per direction and overall."""
    keys = sorted({k for d in by_dir.values() for k in d})
    res = {}
    for key in keys:
        dirs = {}
        for dname, table in by_dir.items():
            if key not in table:
                continue
            dd = np.array(table[key]["d"], dtype=int)
            dirs[dname] = {"n_jobs": int(dd.size), "d_min": int(dd.min()), "d_median": float(np.median(dd)),
                           "d_max": int(dd.max()), "d": dd.tolist(), "nonfinite": table[key]["nonfinite"],
                           "n_incomplete": table[key]["n_incomplete"], "names": table[key]["names"],
                           "p_mean": {str(k): float(np.mean(p_detect(T, dd, k))) for k in ks},
                           "p_L": {str(k): S.quantile_type1(p_detect(T, dd, k), level) for k in ks}}
        p_L = {str(k): min(v["p_L"][str(k)] for v in dirs.values()) for k in ks}
        res[key] = {**classify(key), "directions": dirs, "p_L": p_L, "level": level,
                    "binding_direction": {str(k): min(dirs, key=lambda dn: dirs[dn]["p_L"][str(k)]) for k in ks}}
    return res


# ----------------------------------------------------------------------------------------------
# Savings from measured prover time
# ----------------------------------------------------------------------------------------------
def _as_series(x) -> tuple[list | None, np.ndarray]:
    """Timing series -> (job keys or None for a plain list, seconds). Accepts {"sec_per_job": ...}."""
    if isinstance(x, dict):
        if "sec_per_job" in x:
            return _as_series(x["sec_per_job"])
        keys = sorted(x, key=str)
        return [str(k) for k in keys], np.array([float(x[k]) for k in keys])
    return None, np.array([float(v) for v in x])


def savings(timings: dict | None, level: float, n_boot: int = 20000, seed: int = 7, overrides: dict | None = None,
            names=()) -> dict:
    """S_a for every strategy name in `names` (plus those in the timing file).

    Compute-saving strategies: S = 1 - mean(C_a) / mean(C_job), paired bootstrap over jobs when the two
    series share job keys (or have equal length), S_U = (1 - level) upper percentile. Others: S = 0."""
    overrides = overrides or {}
    out = {}
    strat_t = (timings or {}).get("strategies", {})
    honest = (timings or {}).get("honest")
    all_names = {strategy_key(n): n for n in names}
    for n in strat_t:
        all_names.setdefault(strategy_key(n), n)
    for key, name in sorted(all_names.items()):
        cl = classify(key)
        row = {"key": key, "name": name, **cl}
        if key in overrides:
            row.update(S_hat=float(overrides[key]), S_U=float(overrides[key]), source="assumed (override)", n=None)
        elif cl["category"] in ("fake", "content"):
            row.update(S_hat=0.0, S_U=0.0, source="zero by definition", n=None)
        elif cl["category"] == "unknown":
            row.update(S_hat=None, S_U=None, source="unclassified", n=None)
        else:
            series = next((strat_t[n] for n in strat_t if strategy_key(n) == key), None)
            th = ta = np.array([])
            if series is not None and honest is not None:
                kh, th = _as_series(honest)
                ka, ta = _as_series(series)
                if kh is not None and ka is not None:  # keyed by job: pair on the common jobs
                    common = [k for k in ka if k in set(kh)]
                    ih = {k: i for i, k in enumerate(kh)}
                    ia = {k: i for i, k in enumerate(ka)}
                    th, ta = th[[ih[k] for k in common]], ta[[ia[k] for k in common]]
            ok =len(th) > 0 and len(ta) > 0 and np.all(np.isfinite(th)) and np.all(np.isfinite(ta)) and th.mean() > 0
            if not ok:
                row.update(S_hat=None, S_U=None, source="missing timing", n=None)
            elif len(th) == 1 and len(ta) == 1:  # PREREG 4.1: one E0 measurement, no confidence interval
                point = 1.0 - ta[0] / th[0]
                row.update(S_hat=float(point), S_U=float(min(1.0, point)), n=1, paired=True,
                           source=f"{(timings or {}).get('source_label', 'E0 smoke')}: single measurement, no CI",
                           honest_mean_sec=float(th[0]), strategy_mean_sec=float(ta[0]))
            else:
                paired = len(th) == len(ta)
                point = 1.0 - ta.mean() / th.mean()
                rng = np.random.default_rng(seed)
                if paired:
                    idx = rng.integers(0, len(th), size=(n_boot, len(th)))
                    boot = 1.0 - ta[idx].mean(axis=1) / th[idx].mean(axis=1)
                else:
                    ih = rng.integers(0, len(th), size=(n_boot, len(th)))
                    ia = rng.integers(0, len(ta), size=(n_boot, len(ta)))
                    boot = 1.0 - ta[ia].mean(axis=1) / th[ih].mean(axis=1)
                su = S.safe_quantile(boot, 1.0 - level)
                row.update(S_hat=float(point), S_U=float(min(1.0, su)), source="measured", n=int(len(ta)),
                           paired=paired, honest_mean_sec=float(th.mean()), strategy_mean_sec=float(ta.mean()))
        out[key] = row
    return out


# ----------------------------------------------------------------------------------------------
# Bond interval
# ----------------------------------------------------------------------------------------------
def bond_interval(terms: list[dict], f: float, P: float, L_H: float) -> dict:
    """terms: [{"key", "S_U", "p_eff"}] for compute-saving strategies. Returns the feasibility verdict.

    reason: "ok" | "missing_input" | "p_le_f" (some saving strategy has p_eff <= f: no bond deters it)
            | "honest_loss_budget" (L_H / f - P < 0) | "empty_interval" (lower > upper)."""
    upper = math.inf if f <= 0 else L_H / f - P
    lowers, blocked, missing = {}, [], []
    for t in terms:
        if t.get("S_U") is None or t.get("p_eff") is None:
            missing.append(t["key"])
            continue
        s = max(0.0, float(t["S_U"]))
        if s == 0.0:
            continue
        if t["p_eff"] <= f:
            blocked.append(t["key"])
            continue
        lowers[t["key"]] = max(0.0, s / (t["p_eff"] - f) - P)
    lower = max(lowers.values()) if lowers else 0.0
    binding = max(lowers, key=lowers.get) if lowers else None
    if missing:
        reason = "missing_input"
    elif blocked:
        reason = "p_le_f"
    elif upper < 0:
        reason = "honest_loss_budget"
    elif lower > upper:
        reason = "empty_interval"
    else:
        reason = "ok"
    return {"lower": lower, "upper": upper, "feasible": reason == "ok", "reason": reason,
            "B_min": lower if reason == "ok" else None, "binding": binding, "blocked": blocked, "missing": missing,
            "lowers": lowers}


def feasibility_grid(det: dict, sav: dict, f_U: float, ks=K_GRID, qs=Q_GRID, Ps=P_GRID, LHs=LH_GRID,
                     f_mode: str = "prereg") -> list[dict]:
    """f_mode "prereg" (primary, PREREG 4.2): per-job probabilities on both sides, q p_{a,L}(k) against q f_U,
    i.e. S_U / (q p_L - q f_U) - P <= B <= L_H / (q f_U) - P. "literal": the earlier draft that compared
    q p_{a,L}(k) with the unscaled f_U (appendix sensitivity only)."""
    cells = []
    saving = [k for k, v in sav.items() if v["category"] == "saving"]
    for k in ks:
        for q in qs:
            f = q * f_U if f_mode == "prereg" else f_U
            terms = []
            for key in saving:
                pl = det.get(key, {}).get("p_L", {}).get(str(k))
                terms.append({"key": key, "S_U": sav[key]["S_U"], "p_eff": None if pl is None else q * pl})
            for P in Ps:
                for LH in LHs:
                    cells.append({"k": k, "q": q, "P": P, "L_H": LH, "f": f, **bond_interval(terms, f, P, LH)})
    return cells


def content_bonds(det: dict, sav: dict, f_U: float, ks=K_GRID, qs=Q_GRID, Ps=P_GRID, Gs=G_EXAMPLES,
                  f_mode: str = "prereg") -> list[dict]:
    """For strategies with S_a = 0: bond needed to deter an external gain G, B >= G / (q p_L - q f_U) - P."""
    rows = []
    for key, s in sorted(sav.items()):
        if s["category"] not in ("content", "fake") or key not in det:
            continue
        for k in ks:
            for q in qs:
                f = q * f_U if f_mode == "prereg" else f_U
                p_eff = q * det[key]["p_L"][str(k)]
                ok = p_eff > f
                mult = 1.0 / (p_eff - f) if ok else None
                rows.append({"key": key, "category": s["category"], "k": k, "q": q, "p_eff": p_eff, "f": f,
                             "feasible": ok, "multiplier": mult,
                             "B_min": {f"P{P:g}_G{G:g}": (max(0.0, mult * G - P) if ok else None)
                                       for P in Ps for G in Gs}})
    return rows


# ----------------------------------------------------------------------------------------------
def analyze_bond(gate_cheats: list[dict], e2b_cheats: list[dict], tau, T: int, e3: dict | None,
                 timings: dict | None, alpha: float = 0.05, savings_overrides: dict | None = None,
                 n_boot: int = 20000) -> dict:
    """gate_cheats / e2b_cheats: canonical cheat units (adapters); e3: analyze_e3 output.

    Joint family (PREREG 4.2): {f_U} + {p_L per strategy and recompute direction (2)} + {S_U per compute-saving
    strategy}; every member at alpha / K. f_U is recomputed from E3's (failures, n) at alpha / K."""
    out = {"available": False, "alpha_joint": alpha, "T": T, "notes": []}
    if tau is None:
        out["reason"] = "no tau table (E3) for this model"
        return out
    if e3 is None or e3.get("f_U") is None:
        out["reason"] = "no E3 false-slash bound f_U"
        return out
    by_dir = {}
    if gate_cheats:
        by_dir["A"] = rejectable_steps(gate_cheats, tau, T)
    e2b_B = [u for u in e2b_cheats if u.get("verifier") == "B_fp16"]
    if e2b_B:
        by_dir["B"] = rejectable_steps(e2b_B, tau, T)
    if not by_dir:
        out["reason"] = "no cheat trajectories (GATE units or E2b) to derive d_a"
        return out
    keys = sorted({k for d in by_dir.values() for k in d})
    classes = {k: classify(k) for k in keys}
    family = [k for k in keys if classes[k]["category"] != "unknown"]
    n_saving = sum(1 for k in family if classes[k]["category"] == "saving")
    K = 1 + max(1, len(family)) * N_DIRECTIONS + n_saving
    level = S.bonferroni(alpha, K)
    det = detection_summary(by_dir, T, level)
    sav = savings(timings, level, n_boot=n_boot, overrides=savings_overrides, names=keys)
    x, n = e3["primary"]["failures"], e3["primary"]["n_eval"]
    f_U = S.cp_upper(x, n, level)
    out.update(available=True, family=family, family_size=K,
               family_parts={"f_U": 1, "p_L": max(1, len(family)) * N_DIRECTIONS, "S_U": n_saving},
               level_each=level, directions=sorted(by_dir), f_U=f_U, f_U_e3=float(e3["f_U"]), e3_failures=x, e3_n=n,
               detection=det, savings=sav,
               unknown=[k for k in keys if classes[k]["category"] == "unknown"],
               grid=feasibility_grid(det, sav, f_U, f_mode="prereg"),
               grid_literal=feasibility_grid(det, sav, f_U, f_mode="literal"),
               content=content_bonds(det, sav, f_U, f_mode="prereg"))
    feas = [c for c in out["grid"] if c["feasible"]]
    out["n_cells"] = len(out["grid"])
    out["n_feasible"] = len(feas)
    out["min_feasible"] = min(feas, key=lambda c: c["B_min"]) if feas else None
    miss = sorted({k for c in out["grid"] for k in c["missing"]})
    if miss:
        why = {k: ("no timing" if sav.get(k, {}).get("S_U") is None else "no cheat trajectories (d_a)") for k in miss}
        out["notes"].append(f"compute-saving strategies without input: {why}; affected cells are 'missing_input'")
    if "B" not in by_dir:
        out["notes"].append("no machine-B re-check of the cheat trajectories: p_L uses direction A only "
                            "(the Bonferroni family still counts 2 directions)")
    return out

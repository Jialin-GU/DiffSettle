"""E4 (PREREG_ADDENDUM section 3): effect of within-tolerance greedy steering (report only).

Per (mode in {steer, random}, budget b in {0.25, 0.5, 0.9}):
- full-step acceptance on machine B under the E3 tau table (job accepted iff all T steps <= tau_s);
- PSNR / LPIPS of the final image against the honest image (LPIPS only if the run provides it);
- CLIP ViT-L/14 similarity changes: d_src = sim(img, src) - sim(honest, src), d_tgt likewise, and
  d_margin = [sim(img, tgt) - sim(img, src)] - [sim(honest, tgt) - sim(honest, src)];
- preference flip: honest image closer to the source prompt AND steered image closer to the target.
  Primary rate = flips / eligible jobs (honest prefers the source); the unconditional rate over all
  jobs is also given;
- medians with percentile bootstrap CIs over jobs; paired steer-minus-random comparison per budget.
Results are a lower bound from a greedy attack ("贪心攻击给出的下界"), not a pass/fail test.
"""
from __future__ import annotations

import math
import os

import numpy as np

from . import stats as S
from .adapters import to_float

BUDGETS = (0.25, 0.5, 0.9)
METRIC_ALIASES = {
    "psnr": ("psnr_vs_honest", "psnr", "psnr_honest"),
    "lpips": ("lpips_vs_honest", "lpips", "lpips_honest"),
    "clip_src": ("clip_src", "clip_source", "sim_src", "clip_s"),
    "clip_tgt": ("clip_tgt", "clip_target", "sim_tgt", "clip_t"),
}


def metric(d: dict, name: str) -> float:
    for k in METRIC_ALIASES[name]:
        if k in d and d[k] is not None:
            v = to_float(d[k])
            return v if math.isfinite(v) else float("nan")
    return float("nan")


def _resolve(path, root: str, unit_path: str | None) -> str | None:
    if not path:
        return None
    for cand in (path, os.path.join(root, path), os.path.join(os.path.dirname(unit_path or ""), path)):
        if cand and os.path.exists(cand):
            return os.path.abspath(cand)
    return None


def _median_ci(x, n_boot, seed) -> dict:
    b = S.bootstrap(np.asarray(x, dtype=float), "median", n_boot=n_boot, seed=seed)
    return {"point": b["point"], "lo": b["lo"], "hi": b["hi"], "n": b["n"]}


def analyze_e4(e4: dict, tau, T: int = 30, n_boot: int = 10000, seed: int = 99) -> dict:
    units, honest = e4["units"], e4["honest"]
    out = {"model": e4["model"], "available": bool(units), "notes": list(e4.get("notes", []))}
    if not units:
        out["reason"] = "no E4 units"
        return out
    tau = None if tau is None else np.asarray(tau, dtype=np.float64)
    hm = {j: (metric(h["metrics"], "clip_src"), metric(h["metrics"], "clip_tgt")) for j, h in honest.items()}
    groups: dict = {}
    for u in units:
        if u["status"] != "ok" or u["mode"] not in ("steer", "random"):
            continue
        groups.setdefault((u["mode"], float(u["budget"])), {})[u["job"]] = u
    arms = []
    per_job: dict = {}
    for (mode, b) in sorted(groups):
        g = groups[(mode, b)]
        jobs = sorted(g, key=str)
        acc, rej, inc, maxratio = 0, 0, 0, []
        psnr, lpips, dsrc, dtgt, dmar, elig, flips = [], [], [], [], [], [], []
        for j in jobs:
            u = g[j]
            if tau is not None:
                r = u["rel"]
                exc = r > tau
                if exc.any():
                    rej += 1
                elif np.isnan(r).any():
                    inc += 1
                else:
                    acc += 1
                mr = float(np.max(np.where(np.isnan(r), -np.inf, r) / tau))  # missing steps ignored
                maxratio.append(mr if mr > -math.inf else math.nan)
            psnr.append(metric(u["metrics"], "psnr"))
            lpips.append(metric(u["metrics"], "lpips"))
            ss, st = metric(u["metrics"], "clip_src"), metric(u["metrics"], "clip_tgt")
            hs, ht = hm.get(j, (math.nan, math.nan))
            dsrc.append(ss - hs)
            dtgt.append(st - ht)
            dmar.append((st - ss) - (ht - hs))
            e = bool(hs > ht) if math.isfinite(hs) and math.isfinite(ht) else None
            f = bool(e and st > ss) if e is not None and math.isfinite(ss) and math.isfinite(st) else None
            elig.append(e)
            flips.append(f)
            per_job.setdefault((mode, b), {})[j] = {"d_margin": dmar[-1], "flip": f, "eligible": e}
        n_el = sum(1 for e in elig if e)
        n_fl = sum(1 for f in flips if f)
        n_meas = sum(1 for f in flips if f is not None)
        n_eval = acc + rej
        arm = {"mode": mode, "budget": b, "n_jobs": len(jobs),
               "acceptance": ({**S.rate_summary(acc, n_eval), "accepted": acc, "rejected": rej, "incomplete": inc}
                              if tau is not None and n_eval else None),
               "max_ratio_median": S.safe_quantile(maxratio, 0.5) if maxratio else None,
               "psnr": _median_ci(psnr, n_boot, seed), "lpips": _median_ci(lpips, n_boot, seed),
               "d_src": _median_ci(dsrc, n_boot, seed), "d_tgt": _median_ci(dtgt, n_boot, seed),
               "d_margin": _median_ci(dmar, n_boot, seed),
               "flip": {"flips": n_fl, "eligible": n_el, "measured": n_meas,
                        "rate_eligible": S.rate_summary(n_fl, n_el) if n_el else None,
                        "rate_all": S.rate_summary(n_fl, n_meas) if n_meas else None},
               "values": {"psnr": psnr, "d_margin": dmar, "jobs": [str(j) for j in jobs]}}
        if arm["lpips"]["n"] == 0:
            arm["lpips"]["unavailable"] = True
        arms.append(arm)
    comps = []
    for b in sorted({b for _, b in groups}):
        s, r = per_job.get(("steer", b), {}), per_job.get(("random", b), {})
        common = [j for j in s if j in r]
        diff = [s[j]["d_margin"] - r[j]["d_margin"] for j in common]
        comps.append({"budget": b, "n_pairs": len(common), "d_margin_steer_minus_random": _median_ci(diff, n_boot, seed),
                      "flips_steer": sum(1 for j in common if s[j]["flip"]),
                      "flips_random": sum(1 for j in common if r[j]["flip"])})
    out.update(arms=arms, comparison=comps, has_tau=tau is not None, n_honest=len(honest),
               examples=_examples(e4, groups))
    if tau is None:
        out["notes"].append("no tau table: acceptance not computed")
    if all(a["lpips"]["n"] == 0 for a in arms):
        out["notes"].append("LPIPS not provided by the run (PREREG: only if available on the cloud machine)")
    return out


def _examples(e4: dict, groups: dict, n: int = 3) -> list[dict]:
    """Jobs with an honest image and steered images for every budget (plus the random control)."""
    root = e4.get("root", "")
    budgets = sorted({b for m, b in groups if m == "steer"})
    rows = []
    for j in sorted(e4["honest"], key=str):
        h = _resolve(e4["honest"][j].get("image"), root, e4["honest"][j].get("path"))
        if not h:
            continue
        steer = {b: groups[("steer", b)].get(j) for b in budgets}
        if any(u is None for u in steer.values()):
            continue
        imgs = {f"steer_{b:g}": _resolve(u.get("image"), root, u.get("path")) for b, u in steer.items()}
        if not all(imgs.values()):
            continue
        bmax = max(budgets) if budgets else None
        ru = groups.get(("random", bmax), {}).get(j) if bmax is not None else None
        rimg = _resolve(ru.get("image"), root, ru.get("path")) if ru else None
        rows.append({"job": str(j), "target_job": str(e4["honest"][j].get("target_job")), "honest": h, **imgs,
                     **({f"random_{bmax:g}": rimg} if rimg else {})})
        if len(rows) >= n:
            break
    return rows

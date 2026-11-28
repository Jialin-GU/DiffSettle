"""E1 (GATE.md): bridge to the frozen gate analysis in exp/gate_run.py, plus figure data.

The gate verdict, separation ratios and per-step criterion are NOT recomputed here: the units are
staged (flattened, file-system-safe names; results/ is never written) and exp/gate_run.py::analyze()
is called unchanged; its Markdown output is parsed. This module only adds what analyze() does not
compute: figure data (per-step benign max vs swap min, single-step vs full-rerun errors), descriptive
per-setting statistics and the report-only views of GATE.md section 5 (quantile view; per-step
detection rate at tau = 2 x per-step benign max).
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import shutil
import tempfile

import numpy as np

from . import stats as S
from .adapters import gate_T, load_gate_units, sanitize_name, steps_array

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GATE_RUN = os.path.join(REPO, "exp", "gate_run.py")
VERDICT_EN = {"过关": "pass", "部分过关": "partial pass", "不过关": "fail", "未完成": "incomplete"}


def import_gate_run():
    """Import exp/gate_run.py as a module (it imports torch and vgen; CPU only)."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    spec = importlib.util.spec_from_file_location("vgen_gate_run", GATE_RUN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stage_units(gate_root: str, models, stage: str) -> dict:
    """Copy every gate unit to <stage>/<model>/units/<group>__<sampler>__<setting>__<prompt>.json."""
    counts = {}
    for mk in models:
        units = load_gate_units(gate_root, mk, sampler=None)
        if not units:
            continue
        d = os.path.join(stage, mk, "units")
        os.makedirs(d, exist_ok=True)
        for u in units:
            u = {k: v for k, v in u.items() if k != "_path"}
            name = f"{u['group']}__{u['sampler']}__{sanitize_name(str(u['setting']))}__{u['prompt']}.json"
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                json.dump(u, f)
        counts[mk] = len(units)
    return counts


def parse_analyze(text: str) -> dict:
    """Pull the verdict and per-model numbers out of gate_run.analyze()'s Markdown."""
    out = {"verdict_zh": None, "verdict": None, "models": {}}
    m = re.search(r"\*\*判定：(.+?)\*\*", text)
    if m:
        out["verdict_zh"] = m.group(1)
        out["verdict"] = VERDICT_EN.get(m.group(1), m.group(1))
    m = re.search(r"条件二（[^）]*）：(.+)", text)
    out["condition2"] = None if not m else (not m.group(1).startswith("不成立"))
    out["condition2_text"] = m.group(1).strip() if m else None
    num = r"([0-9.]+(?:e[+-]?\d+)?|inf|nan)"
    for sec in re.split(r"^## ", text, flags=re.MULTILINE)[1:]:
        head, _, body = sec.partition("\n")
        mk = head.split("：")[0].strip()
        rec = {"evaluated": "未评估" not in head and "没有数据" not in body.split("\n\n")[0]}
        r = re.search(r"\*\*分离比 = " + num + r"\*\*", body)
        rec["ratio"] = float(r.group(1)) if r else None
        r = re.search(r"良性组单步误差最大值：" + num + r"（设置 (.+?)，提示词 (\d+)，第 (\d+) 步）", body)
        if r:
            rec["benign_max"] = {"value": float(r.group(1)), "setting": r.group(2), "prompt": int(r.group(3)),
                                 "step": int(r.group(4))}
        r = re.search(r"换模型组单步误差最小值：" + num + r"（(.+?)，提示词 (\d+)，第 (\d+) 步）", body)
        if r:
            rec["swap_min"] = {"value": float(r.group(1)), "setting": r.group(2), "prompt": int(r.group(3)),
                               "step": int(r.group(4))}
        r = re.search(r"逐步口径(成立|不成立)。", body)
        rec["per_step_ok"] = None if not r else r.group(1) == "成立"
        rec["condition1"] = None if rec["ratio"] is None else rec["ratio"] >= 10
        out["models"][mk] = rec
    return out


def run_gate_analyze(gate_root: str, models=("sd15", "sdxl"), keep_stage: str | None = None) -> dict:
    """Stage units, call exp/gate_run.py::analyze() unchanged, parse it. Never writes into gate_root."""
    stage = keep_stage or tempfile.mkdtemp(prefix="vg_gate_stage_")
    try:
        counts = stage_units(gate_root, models, stage)
        if not counts:
            return {"available": False, "reason": f"no gate units under {gate_root}"}
        try:
            gr = import_gate_run()
        except Exception as e:  # torch / vgen not importable in this interpreter
            return {"available": False, "reason": f"cannot import exp/gate_run.py: {type(e).__name__}: {e}",
                    "staged": counts}
        text = gr.analyze(stage, models=tuple(models))
        return {"available": True, "staged_units": counts, "markdown": text, **parse_analyze(text)}
    finally:
        if keep_stage is None:
            shutil.rmtree(stage, ignore_errors=True)


# ----------------------------------------------------------------------------------------------
# Figure data and report-only views (GATE.md 5), computed from the same units
# ----------------------------------------------------------------------------------------------
def _arrays(units, T):
    return [(u, steps_array(u, T)[0]) for u in units]


def per_step_separation(units: list[dict], T: int) -> dict:
    """Per step: benign max, swap min and their ratio (non-finite -> +inf, as in analyze())."""
    arr = _arrays(units, T)
    ben = [r for u, r in arr if u["group"] == "benign"]
    swp = [r for u, r in arr if u["group"] == "swap"]
    if not ben or not swp:
        return {"available": False}
    B, W = np.vstack(ben), np.vstack(swp)
    bmax = [float(np.nanmax(B[:, s])) for s in range(T)]
    smin = [float(np.nanmin(W[:, s])) for s in range(T)]
    ratio = [(sm / bm) if bm > 0 else math.inf for bm, sm in zip(bmax, smin)]
    return {"available": True, "benign_max": bmax, "swap_min": smin, "ratio": ratio,
            "benign_median": [S.safe_quantile(B[:, s], 0.5) for s in range(T)],
            "swap_median": [S.safe_quantile(W[:, s], 0.5) for s in range(T)]}


def settings_summary(units: list[dict], T: int) -> list[dict]:
    rows = []
    for g in ("benign", "swap", "other"):
        for name in sorted({u["setting"] for u in units if u["group"] == g}):
            us = [u for u in units if u["group"] == g and u["setting"] == name]
            R = np.vstack([steps_array(u, T)[0] for u in us])
            full = [u.get("full") or {} for u in us]
            ps = [f.get("psnr") for f in full if f.get("psnr") is not None]
            lat = [f.get("rel_final_latent") for f in full if f.get("rel_final_latent") is not None]
            rows.append({"group": g, "setting": name, "n_prompts": len(us), "single": S.describe(R.ravel()),
                         "per_step_median": [S.safe_quantile(R[:, s], 0.5) for s in range(T)],
                         "per_step_max": [float(np.nanmax(R[:, s])) for s in range(T)],
                         "full_psnr_median": S.safe_quantile(ps, 0.5) if ps else None,
                         "full_rel_latent_median": S.safe_quantile(lat, 0.5) if lat else None,
                         "full_rel_latent_max": float(max(lat)) if lat else None})
    return rows


def section5(units: list[dict], T: int, factor: float = 2.0) -> dict:
    """GATE.md 5 (report only): quantile view and per-step detection at tau = factor x benign max."""
    arr = _arrays(units, T)
    ben = [r for u, r in arr if u["group"] == "benign"]
    if not ben:
        return {"available": False}
    B = np.vstack(ben)
    tau = factor * np.array([np.nanmax(B[:, s]) for s in range(T)])
    swp = [r for u, r in arr if u["group"] == "swap"]
    q = {"benign_q999": S.safe_quantile(B.ravel(), 0.999),
         "swap_q001": S.safe_quantile(np.vstack(swp).ravel(), 0.001) if swp else None}
    det = []
    for g in ("swap", "other"):
        for name in sorted({u["setting"] for u in units if u["group"] == g}):
            R = np.vstack([r for u, r in arr if u["group"] == g and u["setting"] == name])
            valid = ~np.isnan(R)
            hit = (R > tau) & valid
            det.append({"group": g, "setting": name, "step_rate": float(hit.sum() / valid.sum()),
                        "nonfinite": int(np.isinf(R).sum()), "n_cells": int(valid.sum())})
    return {"available": True, "factor": factor, "tau": tau.tolist(), "quantiles": q, "detection": det}


def gate_figure_data(gate_root: str, model: str, T: int | None = None) -> dict:
    units = load_gate_units(gate_root, model, sampler="euler_a")
    if not units:
        return {"available": False}
    T = gate_T(units, T or 30)  # the gate's own step count (its CPU dry run uses T = 3)
    return {"available": True, "n_units": len(units), "T": T, "separation": per_step_separation(units, T),
            "settings": settings_summary(units, T), "section5": section5(units, T)}

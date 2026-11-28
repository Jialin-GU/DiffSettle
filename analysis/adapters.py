"""Thin adapters: runner output files -> canonical in-memory records used by the analyses.

Every assumption about on-disk layout and field names lives in this module (documented in
analysis/SCHEMAS.md). When the final runner schemas (docs/RUNNERS.md, workstream W2) differ, the
intended fix is local: extend FIELD_ALIASES / EXPERIMENT_DIRS or the small parse_* helpers below.

Canonical check unit (one trajectory re-checked by one verifier configuration):
    {"experiment", "model", "job", "producer", "verifier", "split", "cheat", "mode", "budget",
     "target_job", "status", "rel" (np.ndarray, length T), "n_nonfinite", "metrics", "image", "meta", "path"}
`rel[s-1]` is the single-step rel_eps of step s; +inf marks a non-finite residual (GATE.md section 6:
benign -> infinite error, cheat -> detected); NaN marks a step that is missing (not evaluated).
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import re
from typing import Iterable

import numpy as np

T_DEFAULT = 30
CONFIG_ORDER = ("A_fp16", "A_bf16", "A_fp32", "B_fp16", "B_bf16", "B_fp32")
REFERENCE_CONFIG = "A_fp16"  # PREREG 4.3: fixed reference configuration (machine A, fp16)
RSTAR_CONFIGS = ("A_fp16", "B_fp16")  # main precision tier R* on the two machines
EXPERIMENT_DIRS = {"gate": "gate", "e2": "e2", "e2b": "e2b", "e3": "e3", "e4": "e4"}
E3_CALIB_JOBS = range(101, 141)  # PREREG 1: prompt numbers 101-140
E3_TEST_JOBS = range(141, 441)  # PREREG 1: prompt numbers 141-440

DTYPE_ALIASES = {
    "fp16": "fp16", "float16": "fp16", "half": "fp16", "f16": "fp16", "torch.float16": "fp16",
    "bf16": "bf16", "bfloat16": "bf16", "torch.bfloat16": "bf16",
    "fp32": "fp32", "float32": "fp32", "float": "fp32", "f32": "fp32", "torch.float32": "fp32",
    "fp32_notf32": "fp32", "fp32-notf32": "fp32", "fp32_tf32off": "fp32",
}
MODE_ALIASES = {"steer": "steer", "greedy": "steer", "guided": "steer", "attack": "steer",
                "random": "random", "rand": "random", "control": "random", "random_dir": "random",
                "honest": "honest", "base": "honest", "clean": "honest", "reference": "honest"}
# canonical field -> accepted spellings, first match wins (canonical name always first)
FIELD_ALIASES = {
    # W2 (docs/RUNNERS.md 7): "rank" is the PartiPrompts rank; "prompt" there is the prompt TEXT, so it comes last
    "job": ("job", "rank", "job_id", "prompt_no", "prompt_number", "prompt_rank", "prompt_idx", "prompt"),
    "producer": ("producer", "producer_config", "gen", "generator", "gen_config", "prover", "prover_config"),
    "verifier": ("verifier", "verifier_config", "ver", "verify", "recompute", "recompute_config", "checker"),
    "split": ("split", "set", "subset", "phase"),
    "cheat": ("cheat", "attack", "strategy", "cheat_setting"),
    "mode": ("mode", "arm", "variant"),
    "budget": ("budget", "budget_b", "b", "budget_frac", "frac"),
    "target_job": ("target_job", "target_rank", "target", "target_prompt_no"),
    "model": ("model", "model_key"),
    "status": ("status", "state", "outcome"),
}
NOT_EVALUATED = {"oom", "error", "failed", "skipped", "not_evaluated", "missing", "timeout"}


# ----------------------------------------------------------------------------------------------
# Small parsing helpers
# ----------------------------------------------------------------------------------------------
def get_field(d: dict, canon: str, default=None):
    for key in FIELD_ALIASES.get(canon, (canon,)):
        if key in d and d[key] is not None:
            return d[key]
    return default


def to_float(v) -> float:
    """JSON value -> float. None/null and unparsable strings become NaN (handled as non-finite)."""
    if v is None:
        return float("nan")
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(str(v).strip())
    except ValueError:
        return float("nan")


def canon_dtype(x) -> str | None:
    if x is None:
        return None
    return DTYPE_ALIASES.get(str(x).strip().lower())


_CFG_RE = re.compile(r"^\s*(?:machine|gpu)?\s*([AB])\s*[_\-/:|. ]?\s*([A-Za-z0-9_.\-]+)?\s*$", re.IGNORECASE)


def canon_config(x, default_dtype: str | None = None) -> str | None:
    """'A_fp16', 'A-float16', ('B', 'bfloat16'), {'machine': 'A', 'dtype': 'fp32'}, 'A' -> canonical id."""
    if x is None:
        return None
    if isinstance(x, dict):
        m = x.get("machine") or x.get("gpu")
        d = canon_dtype(x.get("dtype") or x.get("precision")) or default_dtype
        return f"{str(m).upper()}_{d}" if m and d else None
    if isinstance(x, (list, tuple)) and len(x) == 2:
        d = canon_dtype(x[1]) or default_dtype
        return f"{str(x[0]).upper()}_{d}" if d else None
    s = str(x).strip()
    mt = _CFG_RE.match(s)
    if not mt:
        return s  # unknown spelling: keep verbatim, the caller reports it
    machine, dt = mt.group(1).upper(), mt.group(2)
    d = canon_dtype(dt) if dt else default_dtype
    if dt and d is None:
        return s
    return f"{machine}_{d}" if d else machine


def machine_of(config: str | None) -> str | None:
    return None if not config else str(config).split("_")[0]


def canon_mode(x) -> str | None:
    return None if x is None else MODE_ALIASES.get(str(x).strip().lower(), str(x).strip().lower())


def sanitize_name(name: str) -> str:
    """File-system-safe form of a setting name ('S1:Lykon/dreamshaper-8' -> 'S1_Lykon_dreamshaper-8')."""
    return re.sub(r"[^A-Za-z0-9._\-]+", "_", name)


# ----------------------------------------------------------------------------------------------
# File discovery
# ----------------------------------------------------------------------------------------------
def read_records(path: str) -> list[dict]:
    """A .json file holding one record or a list of records, or a .jsonl file (one per line)."""
    with open(path, encoding="utf-8") as f:
        if path.endswith(".jsonl"):
            return [json.loads(line) for line in f if line.strip()]
        obj = json.load(f)
    if isinstance(obj, list):
        return [o for o in obj if isinstance(o, dict)]
    if isinstance(obj, dict) and isinstance(obj.get("units"), list):
        return [o for o in obj["units"] if isinstance(o, dict)]
    return [obj] if isinstance(obj, dict) else []


def iter_files(root: str, exclude: Iterable[str] = ()) -> list[str]:
    """All *.json / *.jsonl under root (recursive, sorted), skipping basenames matching `exclude`."""
    if not root or not os.path.isdir(root):
        return []
    out = []
    for pat in ("**/*.json", "**/*.jsonl"):
        out += glob.glob(os.path.join(root, pat), recursive=True)
    ex = tuple(exclude)
    return sorted(p for p in set(out) if not any(os.path.basename(p).startswith(e) for e in ex))


# ----------------------------------------------------------------------------------------------
# Steps -> array
# ----------------------------------------------------------------------------------------------
def steps_array(unit: dict, T: int = T_DEFAULT, notes: list | None = None) -> tuple[np.ndarray, int]:
    """Per-step rel_eps array of length T (+inf = non-finite residual, NaN = missing step).

    Accepts gate_run style "steps": [{"step": s, "rel_eps": v, ...}] (1-based s) or a compact
    "rel_eps": [v_1, ..., v_T]. 0-based step lists (0..T-1) are detected and shifted.
    """
    vals: dict[int, float] = {}
    if isinstance(unit.get("steps"), list):
        for r in unit["steps"]:
            if not isinstance(r, dict) or "step" not in r:
                continue
            vals[int(r["step"])] = to_float(r.get("rel_eps"))
        if vals and 0 in vals and T not in vals:
            vals = {s + 1: v for s, v in vals.items()}
            if notes is not None:
                notes.append("0-based step numbers shifted to 1-based")
    elif isinstance(unit.get("rel_eps"), list):
        vals = {i + 1: to_float(v) for i, v in enumerate(unit["rel_eps"])}
    arr = np.full(T, np.nan)
    n_nonfinite = 0
    for s, v in vals.items():
        if not 1 <= s <= T:
            if notes is not None:
                notes.append(f"step {s} outside 1..{T} ignored")
            continue
        if math.isfinite(v):
            arr[s - 1] = v
        else:
            arr[s - 1] = np.inf
            n_nonfinite += 1
    return arr, n_nonfinite


def unit_status(u: dict) -> str:
    st = str(get_field(u, "status", "ok")).strip().lower()
    return "not_evaluated" if st in NOT_EVALUATED else "ok"


def _normalize(raw: dict, experiment: str, path: str, T: int, default_dtype: str | None = "fp16",
               notes: list | None = None) -> dict:
    rel, n_nf = steps_array(raw, T, notes)
    job = get_field(raw, "job")
    budget = get_field(raw, "budget")
    tgt = get_field(raw, "target_job")
    return {
        "experiment": experiment,
        "model": _model_key(get_field(raw, "model")),
        "job": int(job) if job is not None and str(job).lstrip("-").isdigit() else job,
        "producer": canon_config(get_field(raw, "producer"), default_dtype),
        "verifier": canon_config(get_field(raw, "verifier"), default_dtype),
        "split": (str(get_field(raw, "split")).lower() if get_field(raw, "split") is not None else None),
        "cheat": get_field(raw, "cheat"),
        "mode": canon_mode(get_field(raw, "mode")),
        "budget": None if budget is None else float(budget),
        "target_job": int(tgt) if tgt is not None and str(tgt).lstrip("-").isdigit() else tgt,
        "status": unit_status(raw),
        "rel": rel,
        "n_nonfinite": n_nf,
        "metrics": raw.get("metrics") or {},
        "image": raw.get("image"),
        "tau_sha256": raw.get("tau_sha256") or raw.get("tau_table_sha256"),
        "meta": {k: v for k, v in raw.items() if k not in ("steps", "rel_eps")},
        "path": path,
    }


def load_check_units(root: str, experiment: str, T: int = T_DEFAULT, model: str | None = None,
                     default_dtype: str | None = "fp16", kinds: tuple = ("check",)) -> tuple[list[dict], list[str]]:
    """Load every check unit under root. Records whose "kind" is a side record (vae, pair) are skipped."""
    units, notes = [], []
    for p in iter_files(root, exclude=("tau_table", "env", "timings", "manifest", "prompts")):
        try:
            recs = read_records(p)
        except (OSError, ValueError) as e:
            notes.append(f"unreadable {p}: {e}")
            continue
        for r in recs:
            kind = str(r.get("record", r.get("kind_of_record", "check"))).lower()
            if kind not in kinds:
                continue
            if not (isinstance(r.get("steps"), list) or isinstance(r.get("rel_eps"), list)):
                continue  # not a check unit (e.g. a metrics-only record)
            u = _normalize(r, experiment, p, T, default_dtype, notes)
            if model and not u["model"]:
                u["model"] = model
            units.append(u)
    return units, notes


# ----------------------------------------------------------------------------------------------
# Experiment loaders
# ----------------------------------------------------------------------------------------------
def exp_dir(results_root: str, key: str, model: str | None = None) -> str:
    d = os.path.join(results_root, EXPERIMENT_DIRS[key])
    return os.path.join(d, model) if model else d


def infer_split(u: dict, root: str | None = None) -> str | None:
    """Explicit split field, else a calib/test component of the path below the experiment root,
    else the PREREG prompt-number ranges (101-140 calib, 141-440 test)."""
    if u["split"] in ("calib", "calibration", "cal"):
        return "calib"
    if u["split"] in ("test", "certification", "cert"):
        return "test"
    rel = os.path.relpath(u["path"], root) if root and u.get("path") else os.path.basename(u.get("path") or "")
    parts = re.split(r"[\\/_.]+", rel.lower())
    if "calib" in parts or "calibration" in parts:
        return "calib"
    if "test" in parts:
        return "test"
    if isinstance(u["job"], int):
        if u["job"] in E3_CALIB_JOBS:
            return "calib"
        if u["job"] in E3_TEST_JOBS:
            return "test"
    return None


def _model_key(m) -> str | None:
    """'sd15' or a W2 model description {"key": "sd15", ...} -> 'sd15'."""
    if isinstance(m, dict):
        m = m.get("key")
    return str(m).lower() if m else None


def _first_dir(*cands: str) -> str:
    """First existing directory among the candidates (else the first one, which then reads as empty)."""
    return next((c for c in cands if os.path.isdir(c)), cands[0])


def load_e3(results_root: str, model: str = "sd15", T: int = T_DEFAULT, max_pairs: int = 100) -> dict:
    """E3 check units (calib/test), tau table, VAE records and optional A-vs-B trajectory pairs.

    Layouts: W2 (docs/RUNNERS.md 3, 7.3-7.4): e3/verify/<split>/<V>_verifies_<P>/rNNNN.json with the VAE
    cross-decode nested as "vae_cross", e3/tau/tau_table.json + tau_table.sha256 (hash of the file bytes),
    trajectories e3/traj/<split>/<M>/rNNNN/states.npy; or the W4 draft layout e3/<model>/... (SCHEMAS.md 4.2)."""
    w2 = os.path.isdir(os.path.join(results_root, EXPERIMENT_DIRS["e3"], "verify"))
    root = os.path.join(results_root, EXPERIMENT_DIRS["e3"]) if w2 else exp_dir(results_root, "e3", model)
    units, notes = load_check_units(os.path.join(root, "verify") if w2 else root, "E3", T, model)
    for u in units:
        u["split"] = infer_split(u, root)
        if u["split"] is None:
            notes.append(f"cannot infer calib/test split for {u['path']}")
    tau_path = os.path.join(root, "tau", "tau_table.json") if w2 else os.path.join(root, "tau_table.json")
    tau_raw, tau_bytes, sidecar = None, None, None
    if os.path.exists(tau_path):
        with open(tau_path, "rb") as f:
            tau_bytes = f.read()
        tau_raw = json.loads(tau_bytes.decode("utf-8"))
        side = tau_path[:-5] + ".sha256"
        if os.path.exists(side):
            with open(side, encoding="utf-8") as f:
                txt = f.read().strip()
            sidecar = txt.split()[0].lower() if txt else None
    vae, pairs = [], []
    if w2:
        for u in units:  # the VAE cross-decode lives inside the cross verify units
            vc = u["meta"].get("vae_cross")
            if isinstance(vc, dict):
                vae.append({**_vae_record({**vc, "split": u["split"], "rank": u["job"],
                                           "source": machine_of(u["producer"])}, u["path"]),
                            "status": u["status"]})
        pairs = trajectory_pairs(os.path.join(root, "traj", "test"), max_pairs)
    else:
        for p in iter_files(root):
            if os.path.basename(p).startswith("tau_table"):
                continue
            for r in read_records(p):
                kind = str(r.get("record", "")).lower()
                if kind == "vae" or (kind == "" and "local_max" in r and "steps" not in r and "rel_eps" not in r):
                    vae.append(_vae_record(r, p))
                elif kind == "pair" or (kind == "" and "rel_x" in r and "steps" not in r):
                    pairs.append({"job": get_field(r, "job"), "split": r.get("split"),
                                  "rel_x": [to_float(v) for v in r.get("rel_x", [])], "path": p})
    for v in vae:
        v["split"] = infer_split({"split": v["split"], "path": v["path"], "job": v["job"]}, root)
    return {"model": model, "units": units, "tau_raw": tau_raw, "tau_bytes": tau_bytes, "tau_sidecar": sidecar,
            "tau_path": tau_path if tau_raw is not None else None, "vae": vae, "pairs": pairs, "notes": notes,
            "root": root, "layout": "w2" if w2 else "w4"}


def trajectory_pairs(traj_root: str, max_pairs: int = 100) -> list[dict]:
    """rel_l2(x_s^A, x_s^B) for every state s of jobs generated on both machines (W2 trajectory dirs
    <traj_root>/<M>/rNNNN/states.npy). Read-only; at most max_pairs jobs (the full-rerun curve)."""
    a_dir, b_dir = os.path.join(traj_root, "A"), os.path.join(traj_root, "B")
    if not (os.path.isdir(a_dir) and os.path.isdir(b_dir)):
        return []
    out = []
    for name in sorted(os.listdir(a_dir)):
        pa, pb = os.path.join(a_dir, name, "states.npy"), os.path.join(b_dir, name, "states.npy")
        if not (os.path.exists(pa) and os.path.exists(pb)):
            continue
        xa = np.load(pa, allow_pickle=False).astype(np.float64)
        xb = np.load(pb, allow_pickle=False).astype(np.float64)
        if xa.shape != xb.shape:
            continue
        num_ = np.sqrt(((xa - xb) ** 2).reshape(len(xa), -1).sum(axis=1))
        den = np.maximum(np.sqrt((xa ** 2).reshape(len(xa), -1).sum(axis=1)), 1e-30)
        out.append({"job": int(name[1:]) if name[1:].isdigit() else name, "split": "test",
                    "rel_x": (num_ / den).tolist(), "path": pa})
        if len(out) >= max_pairs:
            break
    return out


def _vae_record(r: dict, path: str) -> dict:
    lm = r.get("local_max", r.get("local_max_8x8", r.get("patch_max")))
    return {"job": get_field(r, "job"), "split": (str(r["split"]).lower() if r.get("split") else None),
            "source": r.get("source", r.get("latent_source", r.get("producer"))),
            "local_max": to_float(lm), "max_abs": to_float(r.get("max_abs")), "psnr": to_float(r.get("psnr")),
            "status": unit_status(r), "path": path}


def load_e2(results_root: str, model: str, T: int = T_DEFAULT) -> dict:
    """E2 honest units (producer x verifier) and E2b cheat units, from e2/<model> and e2b/<model>.
    A unit carrying a cheat/strategy field is E2b wherever it is stored."""
    honest, cheats, notes = [], [], []
    e2 = os.path.join(results_root, EXPERIMENT_DIRS["e2"])
    dirs = {"e2": _first_dir(os.path.join(e2, "verify", model), exp_dir(results_root, "e2", model)),
            # W2: e2/e2b/verify/<V-cfg>/<cheat>__pNN.json (SD1.5 only); W4 draft: e2b/<model>/
            "e2b": _first_dir(os.path.join(e2, "e2b", "verify") if model == "sd15" else "",
                              exp_dir(results_root, "e2b", model))}
    for key, d in dirs.items():
        us, nt = load_check_units(d, "E2", T, model)
        notes += nt
        for u in us:
            if u["cheat"] or key == "e2b":
                u["experiment"] = "E2b"
                if u["producer"] is None:
                    u["producer"] = REFERENCE_CONFIG  # PREREG 2: GATE cheats generated on A under R
                cheats.append(u)
            else:
                honest.append(u)
    for u in honest + cheats:
        if u["verifier"] not in CONFIG_ORDER:
            notes.append(f"unknown verifier config {u['verifier']!r} in {u['path']}")
    return {"model": model, "honest": honest, "cheats": cheats, "notes": notes}


def load_e4(results_root: str, model: str = "sd15", T: int = T_DEFAULT) -> dict:
    """E4 steered / random-control trajectories (re-checked on B) and honest-image metrics."""
    if os.path.isdir(os.path.join(results_root, EXPERIMENT_DIRS["e4"], "verify")):
        return load_e4_w2(results_root, model, T)
    root = exp_dir(results_root, "e4", model)
    units, honest, notes = [], {}, []
    for p in iter_files(root, exclude=("tau_table", "env", "manifest")):
        for r in read_records(p):
            mode = canon_mode(get_field(r, "mode"))
            if mode == "honest":
                job = get_field(r, "job")
                honest[int(job)] = {"metrics": r.get("metrics") or {}, "image": r.get("image"),
                                    "target_job": get_field(r, "target_job"), "path": p}
                continue
            if not (isinstance(r.get("steps"), list) or isinstance(r.get("rel_eps"), list)):
                continue
            u = _normalize(r, "E4", p, T, "fp16", notes)
            if u["verifier"] is None:
                u["verifier"] = "B_fp16"  # PREREG 3: full-step re-check on machine B under R*
            units.append(u)
    return {"model": model, "units": units, "honest": honest, "notes": notes, "root": root}


def _w2_metrics(row: dict) -> dict:
    """W2 score row -> metrics; psnr null with identical_to_honest means +inf (docs/RUNNERS.md 7)."""
    m = {k: row.get(k) for k in ("psnr_vs_honest", "lpips_vs_honest", "clip_src", "clip_tgt")}
    if m["psnr_vs_honest"] is None and row.get("identical_to_honest"):
        m["psnr_vs_honest"] = "inf"
    return m


def load_e4_w2(results_root: str, model: str = "sd15", T: int = T_DEFAULT) -> dict:
    """W2 layout (docs/RUNNERS.md 7.6): e4/verify/B/rNNNN__<variant>.json (B re-check of every variant) and
    e4/score/rNNNN.json (variants[<variant>] metrics); images at <results>/<trajectory.path>/image.png."""
    root = os.path.join(results_root, EXPERIMENT_DIRS["e4"])
    notes, scores = [], {}
    for p in iter_files(os.path.join(root, "score"), exclude=("scorers",)):
        for r in read_records(p):
            if isinstance(r.get("variants"), dict) and r.get("rank") is not None:
                scores[int(r["rank"])] = r
    units, honest = [], {}
    for p in iter_files(os.path.join(root, "verify")):
        for r in read_records(p):
            if not isinstance(r.get("steps"), list):
                continue
            rank, variant = int(r["rank"]), str(r.get("variant", ""))
            sc = (scores.get(rank) or {}).get("variants", {})
            tpath = (r.get("trajectory") or {}).get("path")
            img = os.path.join(results_root, tpath, "image.png") if tpath else None
            img = img if img and os.path.exists(img) else None
            if canon_mode(r.get("mode")) == "honest" or variant == "honest":
                honest[rank] = {"metrics": _w2_metrics(sc.get("honest", {})), "image": img,
                                "target_job": r.get("target_rank"), "path": p}
                continue
            u = _normalize({**r, "metrics": _w2_metrics(sc.get(variant, {})), "image": img}, "E4", p, T, "fp16", notes)
            u["verifier"] = canon_config(r.get("verifier_config") or r.get("verifier_machine") or "B", "fp16")
            units.append(u)
    for rank, sc in scores.items():  # honest metrics even if the honest trajectory was not re-checked
        honest.setdefault(rank, {"metrics": _w2_metrics(sc["variants"].get("honest", {})), "image": None,
                                 "target_job": sc.get("target_rank"), "path": None})
    if not scores:
        notes.append("no e4/score files: PSNR/LPIPS/CLIP metrics unavailable")
    return {"model": model, "units": units, "honest": honest, "notes": notes, "root": root}


# ----------------------------------------------------------------------------------------------
# GATE (E1) units: exp/gate_run.py layout, read recursively (setting names may contain '/' or ':')
# ----------------------------------------------------------------------------------------------
def load_gate_units(gate_root: str, model: str, sampler: str | None = "euler_a") -> list[dict]:
    """Raw gate_run unit dicts (group, setting, sampler, prompt, steps, full) for one model."""
    units = []
    for p in iter_files(os.path.join(gate_root, model, "units"), exclude=("vae",)):
        for r in read_records(p):
            if "group" in r and "steps" in r and (sampler is None or r.get("sampler") == sampler):
                r = dict(r)
                r["_path"] = p
                units.append(r)
    return units


def gate_units_to_canonical(units: list[dict], T: int = T_DEFAULT) -> list[dict]:
    """Gate cheat/benign units as canonical records (verifier = machine A under R = A_fp16)."""
    out = []
    for r in units:
        rel, n_nf = steps_array(r, T)
        out.append({"experiment": "E1", "group": r["group"], "cheat": r["setting"], "job": r.get("prompt"),
                    "producer": "A_fp16", "verifier": "A_fp16", "rel": rel, "n_nonfinite": n_nf,
                    "status": "ok", "full": r.get("full") or {}, "path": r.get("_path")})
    return out


def load_timings(gate_root: str, model: str, T: int = T_DEFAULT) -> dict | None:
    """Prover GPU time per job for the net saving S_a (PREREG 4.1).

    Primary: the W2 E0 smoke measurement <results>/smoke/A/timing.json (docs/RUNNERS.md 7.8):
    s_per_cfg_median per item x CFG calls per job (skip-even: ceil(T/2), others T, as
    exp/smoke_run.py::gate_plan), normalised by the honest item R. One measurement, no per-job spread,
    so S_U = S_hat ("single measurement, no CI"). Fallback: gate/<model>/timings.json with per-job
    seconds (W4 draft schema vgen.timings/1), labelled as such."""
    sp = os.path.join(os.path.dirname(os.path.abspath(gate_root)), "smoke", "A", "timing.json")
    if os.path.exists(sp):
        with open(sp, encoding="utf-8") as f:
            sm = json.load(f)
        s = {it["item"]: float(it["s_per_cfg_median"]) for it in sm.get("items", [])
             if it.get("model") == model and it.get("status") == "ok" and it.get("s_per_cfg_median") is not None}
        if "R" in s:
            calls = {"skip_even": T // 2 + T % 2, "distilled": T}
            return {"schema": "vgen.timings/1", "model": model, "machine": "A", "unit": "seconds", "_path": sp,
                    "source": "E0 smoke s_per_cfg_median x CFG calls per job (single measurement, no CI)",
                    "source_label": "E0 smoke", "calls_per_job": {"R": T, **calls}, "s_per_cfg": s,
                    "honest": [T * s["R"]], "strategies": {k: [n * s[k]] for k, n in calls.items() if k in s}}
    p = os.path.join(gate_root, model, "timings.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            t = json.load(f)
        t["_path"] = p
        t.setdefault("source_label", "per-job timings.json (W4 draft schema)")
        return t
    return None


def load_chain_costs(path: str) -> dict:
    """E5 on-chain cost from W1's results/chain/costs.json (a real CPU measurement on a local anvil chain, used
    as is in every mode): gas and blobs per lifecycle path (per model), ETH per path at the PREREG price grid
    (with W1's below_eip7918_floor marks), and the per-image amortisation over N and q. N > 1 rows are
    lower-bound projections (no batch commitment implemented); eth_per_image_with_attestation adds a
    per-image attestation write. `path` may be the file or a results root containing chain/costs.json."""
    p = path if path.endswith(".json") else os.path.join(path, "chain", "costs.json")
    if not os.path.exists(p):
        return {"available": False, "reason": f"no {p}"}
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    keep = ("job", "path", "k", "outcome", "gas_total", "gas_without_withdraw", "blob_gas_total", "blobs_total", "blocks",
            "delivered_objects", "deliver_txs", "steps")
    paths = {mk: [{**{k: r.get(k) for k in keep}, "n_tx": len(r.get("txs", []))} for r in rows]
             for mk, rows in (d.get("paths") or {}).items()}
    costs = d.get("costs") or {}
    return {"available": bool(paths), "path": p, "T": d.get("T"), "paths": paths,
            "grid": {mk: c.get("grid", []) for mk, c in costs.items()},
            "amortized": {mk: c.get("amortized", []) for mk, c in costs.items()},
            "deploy_gas": d.get("deploy_gas"), "profile_gas": d.get("profile_gas"), "env": d.get("env"),
            "fixture": bool(d.get("fixture"))}


E2E_LABELS = {"A_honest": "honest", "B_skip_cheat": "skip-step cheat", "C_grey_appeal": "grey zone",
              "D_lowres_cheat": "low-resolution cheat"}


def load_e2e(path: str) -> dict:
    """E8 end-to-end demo outcomes from W1's results/e2e/e2e_results.json (a real CPU run, used in every mode)."""
    if not os.path.exists(path):
        return {"available": False, "reason": f"no {path}"}
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    jobs = d.get("jobs") or {}
    rows = [{"name": k, "label": E2E_LABELS.get(k, k.split("_", 1)[-1].replace("_", " ")), "outcome": j.get("outcome"),
             "gas_total": j.get("gas_total")} for k, j in sorted(jobs.items(), key=lambda kv: kv[1].get("id", 0))]
    return {"available": bool(rows), "path": path, "jobs": rows, "all_as_expected": d.get("all_outcomes_as_expected")}


def gate_T(units: list[dict], default: int = T_DEFAULT) -> int:
    steps = [int(r["step"]) for u in units for r in u.get("steps", []) if isinstance(r, dict) and "step" in r]
    return max(steps) if steps else default


# ----------------------------------------------------------------------------------------------
# CPU pilot CSVs (exp/cpu_pilot.py) -> gate-like units; used as a realistic read-only fixture
# ----------------------------------------------------------------------------------------------
def load_pilot_steps(run_dir: str) -> list[dict]:
    """results/pilot/<run>/steps_*.csv rows -> gate_run style units (group benign/other)."""
    units: dict[tuple, dict] = {}
    for fn in sorted(glob.glob(os.path.join(run_dir, "steps_*.csv"))):
        with open(fn, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                group = "benign" if row["kind"] == "benign" else "other"
                key = (group, row["setting"], int(row["prompt"]))
                u = units.setdefault(key, {"group": group, "setting": row["setting"], "sampler": "euler_a",
                                           "prompt": int(row["prompt"]), "steps": [], "full": {}})
                u["steps"].append({"step": int(row["step"]), "t": int(row["t"]), "rel_eps": float(row["rel_eps"])})
    for u in units.values():
        u["steps"].sort(key=lambda r: r["step"])
    return list(units.values())

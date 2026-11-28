"""One command: every W4 analysis on a results root, then LaTeX tables, numbers.tex and PDF figures.

    .venv/Scripts/python.exe analysis/run_all.py --results results     # real data (layout: analysis/SCHEMAS.md)
    .venv/Scripts/python.exe analysis/run_all.py --fixtures            # synthetic tests/fixtures/analysis

Outputs (defaults): paper/generated/data/analysis_results.json (+ GATE_RESULTS.md from exp/gate_run.py),
paper/generated/*.tex, paper/figs/generated/*.pdf. The results root is only read, never written.
Figures need matplotlib, which this interpreter lacks: they are drawn by a separate interpreter
(--plot-python, $VG_PLOT_PYTHON, or the IGF environment) running analysis/make_figures.py in isolated
mode (-I -B: no bytecode or other files written into that environment).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import glob
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # never touch a GPU (gate_run imports torch)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

from analysis import adapters as A  # noqa: E402
from analysis import bond_region, cert_analysis, committee_sim, gate_bridge, make_tables, matrix_analysis  # noqa: E402
from analysis import steer_analysis  # noqa: E402

FIXTURE_ROOT = os.path.join(REPO, "tests", "fixtures", "analysis")
DEFAULT_PLOT_PYTHON = "F:/3D-front/3D-BENCHMARK/venv/Scripts/python.exe"
DEFAULT_CHAIN_COSTS = os.path.join(REPO, "results", "chain", "costs.json")
DEFAULT_E2E = os.path.join(REPO, "results", "e2e", "e2e_results.json")


def clean(o):
    """JSON-safe copy: numpy -> Python, NaN -> null, +-inf -> "inf"/"-inf", sets -> sorted lists."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, set):
        return [clean(v) for v in sorted(o, key=str)]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return f
    return o


def code_digest() -> str:
    h = hashlib.sha256()
    for p in sorted(glob.glob(os.path.join(REPO, "analysis", "*.py"))):
        with open(p, "rb") as f:
            h.update(os.path.basename(p).encode() + b"\0" + f.read())
    return h.hexdigest()


def is_fixture_root(root: str) -> bool:
    p = os.path.join(root, "MANIFEST.json")
    if not os.path.exists(p):
        return False
    with open(p, encoding="utf-8") as f:
        return bool(json.load(f).get("fixture"))


def run_analyses(results_root: str, models=("sd15", "sdxl"), T: int = 30, n_boot: int = 10000,
                 fixture: bool = False, tau_override: str | None = None, savings_overrides: dict | None = None,
                 skip_gate_analyze: bool = False, chain_costs: str | None = None) -> dict:
    notes = []
    R: dict = {"meta": {"fixture": fixture, "results_root": os.path.relpath(results_root, REPO),
                        "generated": _dt.datetime.now().isoformat(timespec="seconds"), "T": T, "n_boot": n_boot,
                        "code_sha256": code_digest(), "python": platform.python_version(),
                        "numpy": np.__version__, "notes": notes}}
    # E1 gate: verdict from exp/gate_run.py analyze() (unchanged), plus figure data
    gate_root = os.path.join(results_root, A.EXPERIMENT_DIRS["gate"])
    R["gate"] = {"analyze": ({"available": False, "reason": "skipped (--skip-gate-analyze)"} if skip_gate_analyze
                             else gate_bridge.run_gate_analyze(gate_root, models)),
                 "figures": {mk: gate_bridge.gate_figure_data(gate_root, mk, T) for mk in models}}
    # E3 certification -> tau table for everything downstream
    e3 = A.load_e3(results_root, "sd15", T)
    R["e3"] = cert_analysis.analyze_e3(e3, T)
    tau, tau_src = None, None
    if tau_override:
        with open(tau_override, encoding="utf-8") as f:
            tau = [float(x) for x in json.load(f)["tau"]]
        tau_src = f"--tau-table {tau_override} (NOT the E3 table)"
        notes.append(f"downstream analyses use {tau_src}")
    elif R["e3"].get("available") and R["e3"].get("valid"):
        tau, tau_src = R["e3"]["tau"], f"E3 ({R['e3']['tau_source']})"
    else:
        notes.append("no valid E3 tau table: tau-dependent parts of E2/E4/E7 are not evaluated")
    R["meta"]["tau_source"] = tau_src
    # E2 / E2b
    R["e2"], e2_data = {}, {}
    for mk in models:
        e2_data[mk] = A.load_e2(results_root, mk, T)
        R["e2"][mk] = matrix_analysis.analyze_e2(e2_data[mk], tau if mk == "sd15" else None, T)
    # E4
    R["e4"] = steer_analysis.analyze_e4(A.load_e4(results_root, "sd15", T), tau, T, n_boot=n_boot)
    # E7: bond region and committee simulation (SD1.5, where the tau table lives)
    gate_cheats = A.gate_units_to_canonical(
        [u for u in A.load_gate_units(gate_root, "sd15") if u["group"] in ("swap", "other")], T)
    e2b = e2_data.get("sd15", {"cheats": []})["cheats"]
    R["bond"] = bond_region.analyze_bond(gate_cheats, e2b, tau, T, R["e3"] if R["e3"].get("available") else None,
                                         A.load_timings(gate_root, "sd15"), savings_overrides=savings_overrides,
                                         n_boot=max(2000, n_boot))
    # E5 on-chain cost: always W1's real CPU measurement (results/chain/costs.json), also with --fixtures
    R["e5"] = A.load_chain_costs(chain_costs or DEFAULT_CHAIN_COSTS)
    R["e8"] = A.load_e2e(DEFAULT_E2E)  # E8 demo outcomes: W1's real CPU run, also with --fixtures
    R["committee"] = (committee_sim.analyze_committee(e2_data["sd15"], tau, T, n_boot=n_boot)
                      if "sd15" in e2_data else {"available": False, "reason": "no SD1.5 E2 data"})
    return clean(R)


def plot_python(explicit: str | None) -> str | None:
    for cand in (explicit, os.environ.get("VG_PLOT_PYTHON"), DEFAULT_PLOT_PYTHON):
        if cand and os.path.exists(cand):
            return cand
    return None


def make_figures(data_json: str, fig_dir: str, py: str | None) -> dict:
    if py is None:
        return {"ok": False, "reason": "no matplotlib interpreter found (--plot-python / VG_PLOT_PYTHON)"}
    env = dict(os.environ)
    env["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "vg_mplconfig")
    env["CUDA_VISIBLE_DEVICES"] = ""
    os.makedirs(env["MPLCONFIGDIR"], exist_ok=True)
    cmd = [py, "-I", "-B", os.path.join(REPO, "analysis", "make_figures.py"), "--data", data_json, "--out", fig_dir]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, cwd=REPO)
    return {"ok": p.returncode == 0, "returncode": p.returncode, "stdout": p.stdout[-4000:], "stderr": p.stderr[-4000:],
            "interpreter": py}


def summary_lines(R: dict) -> list[str]:
    out = [f"data status: {'FIXTURE (synthetic, not results)' if R['meta']['fixture'] else 'RESULTS'}"]
    g = R["gate"]["analyze"]
    out.append(f"E1 gate: {g.get('verdict') if g.get('available') else 'not evaluated: ' + str(g.get('reason'))}")
    e = R["e3"]
    if e.get("available"):
        p = e["primary"]
        out.append(f"E3: {p['failures']}/{p['n_eval']} false slashes, f_U = {e.get('f_U')}, tau check "
                   f"{e['tau_check'].get('status')}, valid = {e.get('valid')}")
    else:
        out.append(f"E3: not evaluated ({e.get('reason')})")
    for mk, m in R["e2"].items():
        out.append(f"E2 {mk}: {'%d pairs' % len(m.get('pairs', [])) if m.get('available') else 'not evaluated'}")
    out.append(f"E4: {'%d arms' % len(R['e4'].get('arms', [])) if R['e4'].get('available') else 'not evaluated'}")
    b = R["bond"]
    out.append(f"E7 bond: {'%s/%s feasible cells' % (b['n_feasible'], b['n_cells']) if b.get('available') else 'not evaluated: ' + str(b.get('reason'))}")
    c = R["committee"]
    out.append(f"E7 committee: {'%d rows, worst config %s' % (len(c['rows']), c['worst_config']) if c.get('available') else 'not evaluated: ' + str(c.get('reason'))}")
    e5 = R.get("e5", {})
    out.append(f"E5 cost table: {'from ' + os.path.relpath(e5['path'], REPO) if e5.get('available') else 'not available: ' + str(e5.get('reason'))}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--results", help="results root (gate/, e2/, e2b/, e3/, e4/ inside)")
    src.add_argument("--fixtures", action="store_true", help="use the synthetic tests/fixtures/analysis tree")
    ap.add_argument("--data-dir", default=os.path.join(REPO, "paper", "generated", "data"))
    ap.add_argument("--tex-dir", default=os.path.join(REPO, "paper", "generated"))
    ap.add_argument("--fig-dir", default=os.path.join(REPO, "paper", "figs", "generated"))
    ap.add_argument("--plot-python", default=None, help="interpreter with matplotlib for the figures")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--models", nargs="+", default=["sd15", "sdxl"])
    ap.add_argument("--T", type=int, default=30)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--tau-table", default=None, help="override tau table JSON ({'tau': [...]}); labelled in outputs")
    ap.add_argument("--assume-saving", action="append", default=[], metavar="KEY=S",
                    help="assumed (not measured) saving for a strategy, e.g. skip_even=0.5; labelled in outputs")
    ap.add_argument("--skip-gate-analyze", action="store_true", help="do not import exp/gate_run.py (no torch)")
    ap.add_argument("--chain-costs", default=DEFAULT_CHAIN_COSTS,
                    help="E5 cost file (default: W1's real results/chain/costs.json, in every mode)")
    a = ap.parse_args(argv)
    root = FIXTURE_ROOT if a.fixtures else os.path.abspath(a.results)
    fixture = bool(a.fixtures) or is_fixture_root(root)
    overrides = {}
    for item in a.assume_saving:
        k, _, v = item.partition("=")
        overrides[k.strip()] = float(v)
    R = run_analyses(root, tuple(a.models), a.T, a.n_boot, fixture, a.tau_table, overrides or None,
                     a.skip_gate_analyze, a.chain_costs)
    if overrides:
        R["meta"]["notes"].append(f"ASSUMED savings (not measured): {overrides}")
    os.makedirs(a.data_dir, exist_ok=True)
    data_json = os.path.join(a.data_dir, "analysis_results.json")
    with open(data_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(R, f, indent=1, ensure_ascii=False, allow_nan=False)
    md = R["gate"]["analyze"].get("markdown")
    if md:
        with open(os.path.join(a.data_dir, "GATE_RESULTS.md"), "w", encoding="utf-8", newline="\n") as f:
            f.write(("<!-- FIXTURE: synthetic data, NOT results -->\n" if fixture else "") + md)
    tex = make_tables.write_all(R, a.tex_dir)
    fig = {"ok": False, "reason": "--no-figures"} if a.no_figures else make_figures(data_json, a.fig_dir,
                                                                                    plot_python(a.plot_python))
    for line in summary_lines(R):
        print(line)
    print(f"wrote {data_json}")
    print(f"wrote {len(tex)} TeX files to {a.tex_dir}: {', '.join(tex)}")
    if fig.get("ok"):
        print(fig["stdout"].strip())
    else:
        print(f"figures not produced: {fig.get('reason') or fig.get('stderr', '')[-2000:]}")
    return 0 if (fig.get("ok") or a.no_figures) else 2


if __name__ == "__main__":
    sys.exit(main())

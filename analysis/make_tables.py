"""booktabs LaTeX tables and the numbers file (\\vg... macros) from analysis_results.json.

    .venv/Scripts/python.exe -m analysis.make_tables --data paper/generated/data/analysis_results.json \
        --out paper/generated

Every table is a complete `table` environment (caption above, LNCS style) that the paper can \\input.
numbers.tex defines every macro of MACRO_DOCS (also listed in analysis/SCHEMAS.md); a value that is
not available is "n/a", so the paper always compiles. Fixture data is labelled in every caption and,
through \\vgFixtureMark, in every macro value.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re

MODEL_TAG = {"sd15": "SDOneFive", "sdxl": "SDXL"}
MODEL_NAME = {"sd15": "SD1.5", "sdxl": "SDXL"}
NUM_WORD = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 7: "Seven", 8: "Eight"}
BUDGET_TAG = {0.25: "BTwentyFive", 0.5: "BFifty", 0.9: "BNinety"}
CONFIG_TEX = {"A_fp16": "A-fp16", "A_bf16": "A-bf16", "A_fp32": "A-fp32", "B_fp16": "B-fp16", "B_bf16": "B-bf16",
              "B_fp32": "B-fp32"}
FIXTURE_CAPTION = r"\textbf{[FIXTURE -- synthetic data, not results]} "

# ----------------------------------------------------------------------------------------------
# Macro registry: name -> description (keep in sync with analysis/SCHEMAS.md; a test checks it)
# ----------------------------------------------------------------------------------------------
MACRO_DOCS = {
    "vgDataStatus": "FIXTURE or RESULTS",
    # E1 gate (parsed from exp/gate_run.py analyze())
    "vgGateVerdict": "GATE verdict: pass / partial pass / fail / incomplete",
    "vgGateCondTwo": "GATE condition 2 (some benign setting has full-rerun median PSNR < 30 dB): holds / does not hold",
    "vgSepRatioSDOneFive": "GATE separation ratio, SD1.5",
    "vgSepRatioSDXL": "GATE separation ratio, SDXL",
    "vgBenignMaxSDOneFive": "GATE max benign single-step rel_eps, SD1.5",
    "vgBenignMaxSDXL": "GATE max benign single-step rel_eps, SDXL",
    "vgSwapMinSDOneFive": "GATE min model-swap single-step rel_eps, SD1.5",
    "vgSwapMinSDXL": "GATE min model-swap single-step rel_eps, SDXL",
    "vgPerStepOkSDOneFive": "GATE per-step criterion holds (yes/no), SD1.5",
    "vgPerStepOkSDXL": "GATE per-step criterion holds (yes/no), SDXL",
    # E3 certification
    "vgCertNCalib": "E3 calibration jobs used",
    "vgCertNTest": "E3 test jobs evaluated",
    "vgCertNMissing": "E3 test jobs not evaluated (missing or incomplete)",
    "vgCertFailures": "E3 false slashes (c = 3)",
    "vgFHat": "E3 false-slash rate (percent)",
    "vgFUpper": "E3 one-sided 95% Clopper-Pearson upper bound f_U (percent)",
    "vgFUpperRaw": "f_U as a decimal",
    "vgFCILow": "E3 two-sided 95% interval, lower end (percent)",
    "vgFCIHigh": "E3 two-sided 95% interval, upper end (percent)",
    "vgCertFailuresAB": "E3 jobs failing in direction A>B",
    "vgCertFailuresBA": "E3 jobs failing in direction B>A",
    "vgTauC": "preregistered tolerance factor c",
    "vgTauCSens": "sensitivity tolerance factor",
    "vgCertFailuresCTwo": "E3 false slashes with c = 2 (report only)",
    "vgFUpperCTwo": "f_U with c = 2 (percent)",
    "vgTauMin": "smallest tau_s",
    "vgTauMax": "largest tau_s",
    "vgTauDigest": "tau table digest (first 16 hex digits)",
    "vgTauCheck": "tau table hash check: ok / problem / missing",
    "vgSelfNoiseMax": "same-machine re-run noise floor (max rel_eps, calibration)",
    "vgCertMaxRatio": "max rel_eps / tau_s over the E3 test set (finite values)",
    "vgTauImg": "E3 image tolerance tau_img (8x8 patch mean abs diff, 0-255 levels)",
    "vgVaeExceed": "E3 test jobs exceeding tau_img",
    "vgVaeExceedRate": "E3 decode exceedance rate (percent)",
    "vgVaeUpper": "one-sided 95% upper bound of the decode exceedance rate (percent)",
    # E2 / E2b
    "vgMatrixJobsSDOneFive": "E2 jobs, SD1.5",
    "vgMatrixJobsSDXL": "E2 jobs, SDXL",
    "vgAccRstarCrossSDOneFive": "E2 min job acceptance of the R* cross-machine pairs (percent), SD1.5",
    "vgAccBfSixteenMinSDOneFive": "E2 min job acceptance over pairs involving bf16 (percent), SD1.5",
    "vgBfSixteenSupportedSDOneFive": "bf16 tier supports the detection guarantee (yes/no), SD1.5",
    "vgSplitRateSDOneFive": "E2 pairwise verdict-split rate over all verifier pairs (percent), SD1.5",
    "vgSplitRateRstarSDOneFive": "E2 verdict-split rate between the two R* verifiers (percent), SD1.5",
    "vgMaxRatioRstarCrossSDOneFive": "E2 max rel_eps / tau_s over the R* cross pairs, SD1.5",
    "vgPNinetyNineRstarCrossSDXL": "E2 p99 rel_eps of the SDXL fp16 cross-machine pairs (no tau table)",
    "vgEtwobDetSOne": "E2b min over verifier configs of the step detection rate, model swap S1 (percent)",
    "vgEtwobDetLcm": "E2b min step detection rate, LCM-LoRA 0.5 (percent)",
    "vgEtwobDetIntEight": "E2b min step detection rate, int8 (percent)",
    "vgEtwobDetSkip": "E2b min step detection rate, skip-even (percent)",
    # E4
    "vgSteerJobs": "E4 jobs",
    "vgSteerEligible": "E4 jobs whose honest image prefers the source prompt",
    **{f"vg{m}Acc{b}": f"E4 full-step acceptance, {m.lower()} arm, b = {v} (percent)"
       for m in ("Steer", "Rand") for v, b in BUDGET_TAG.items()},
    **{f"vg{m}Flip{b}": f"E4 preference-flip rate among eligible jobs, {m.lower()} arm, b = {v} (percent)"
       for m in ("Steer", "Rand") for v, b in BUDGET_TAG.items()},
    **{f"vgSteerPsnr{b}": f"E4 median PSNR vs honest image, steer arm, b = {v} (dB)" for v, b in BUDGET_TAG.items()},
    **{f"vgSteerMargin{b}": f"E4 median CLIP margin change, steer arm, b = {v}" for v, b in BUDGET_TAG.items()},
    **{f"vgSteerMarginLo{b}": f"E4 bootstrap 95% CI low, margin change, b = {v}" for v, b in BUDGET_TAG.items()},
    **{f"vgSteerMarginHi{b}": f"E4 bootstrap 95% CI high, margin change, b = {v}" for v, b in BUDGET_TAG.items()},
    "vgSteerMinusRandMarginBNinety": "E4 median paired margin difference steer - random, b = 0.9",
    # E7 bond region
    "vgBondFamilySize": "joint Bonferroni family size K = 1 (f_U) + 2 x strategies (p_L) + compute-saving strategies (S_U)",
    "vgBondLevelEach": "per-statement level alpha / K",
    "vgBondFUpper": "f_U used in the bond formula, recomputed at alpha / K (percent)",
    "vgBondFeasibleCells": "feasible grid cells (PREREG formula)",
    "vgBondTotalCells": "grid cells",
    "vgBondFeasPZeroLHOne": "feasible (k, q) cells out of 20 at P = 0, L_H = 0.01",
    "vgBondFeasPZeroLHTen": "feasible (k, q) cells out of 20 at P = 0, L_H = 0.1",
    "vgBondFeasPOneLHOne": "feasible (k, q) cells out of 20 at P = 1, L_H = 0.01",
    "vgBondFeasPOneLHTen": "feasible (k, q) cells out of 20 at P = 1, L_H = 0.1",
    "vgBondMin": "smallest feasible bond over the grid (C_job) or infeasible",
    "vgBondMinCell": "grid cell of the smallest feasible bond",
    "vgBondLiteralFeasibleCells": "feasible cells with the unscaled-f_U draft formula (appendix sensitivity only)",
    "vgSaveSkip": "net saving S_a of skip-even (percent of C_job)",
    "vgSaveSkipUpper": "upper bound S_{a,U} of skip-even (percent)",
    "vgSaveDistilled": "net saving of the distilled model (percent)",
    "vgSaveDistilledUpper": "upper bound S_{a,U} of the distilled model (percent)",
    **{f"vgPLowSkipK{NUM_WORD[k]}": f"p_L(k = {k}) of skip-even" for k in (1, 2, 4, 8)},
    **{f"vgPLowIntEightK{NUM_WORD[k]}": f"p_L(k = {k}) of int8" for k in (1, 2, 4, 8)},
    "vgContentMultSOneKFour": "bond multiplier 1/(p_eff - f_U) for model swap S1 at q = 1, k = 4",
    "vgContentUndeterrable": "content/no-saving strategies with no deterring bond even at q = 1, k = 8",
    "vgContentUndeterrableList": "their names",
    # E7 committee
    "vgCommWorst": "worst (largest-error) verifier configuration",
    **{f"vgCommFS{c}{r}M{NUM_WORD[m]}": f"committee honest job-level false slash (full audit), {c.lower()}, {r}, m = {m} (percent)"
       for c in ("Uniform", "Worst") for r in ("Median", "ThreeState") for m in (1, 3, 5, 7)},
    **{f"vgCommGreyUniformM{NUM_WORD[m]}": f"three-state grey-zone rate on honest steps, uniform, m = {m} (percent)"
       for m in (1, 3, 5, 7)},
    **{f"vgCommRecompUniformM{NUM_WORD[m]}": f"expected recomputations per audited step, three-state, uniform, m = {m}"
       for m in (1, 3, 5, 7)},
    **{f"vgCommMissIntEight{r}M{NUM_WORD[m]}": f"step-level miss rate of int8, uniform, {r}, m = {m} (percent)"
       for r in ("Median", "ThreeState") for m in (1, 3, 5, 7)},
}
# Names used by the paper (W5, paper/numbers_placeholder.tex) for W4 numbers; same values as above
# where both exist. The paper loads numbers.tex first, so these override its \providecommand fallbacks.
PAPER_MACRO_DOCS = {
    "vgSepRatioSD": "paper name: GATE separation ratio, SD1.5",
    "vgSepRatioXL": "paper name: GATE separation ratio, SDXL",
    "vgSepRatioMin": "paper name: smaller of the two GATE separation ratios",
    "vgBenignMaxSD": "paper name: GATE max benign rel_eps, SD1.5",
    "vgBenignMaxXL": "paper name: GATE max benign rel_eps, SDXL",
    "vgSubMinSD": "paper name: GATE min substitution (model swap) rel_eps, SD1.5",
    "vgSubMinXL": "paper name: GATE min substitution rel_eps, SDXL",
    "vgPSNRMinMedian": "paper name: lowest median full-rerun PSNR over benign settings and models (dB)",
    "vgPSNRMinSetting": "paper name: model and benign setting attaining it, e.g. SDXL, B9",
    "vgPerStepRule": "paper name: per-step criterion (GATE 5), holds / fails per model",
    "vgMatrixAccFp": "paper name: E2 min job acceptance over producer-verifier pairs without bf16 (percent), SD1.5",
    "vgMatrixAccBf": "paper name: E2 min job acceptance over pairs involving bf16 (percent), SD1.5",
    "vgBfVerdict": "paper name: bf16 tier supported / not supported (PREREG 2 rule), SD1.5",
    "vgSplitRateMax": "paper name: E2 max pairwise verdict-split rate between two verifier configurations (percent)",
    "vgCheatDetectMin": "paper name: E2b min step detection rate over cheats x verifier configurations (percent)",
    "vgFalseSlashCount": "paper name: E3 false slashes among the test jobs",
    "vgSameMachineMax": "paper name: same-machine recomputation noise floor (max rel_eps)",
    "vgImgExceed": "paper name: E3 image-check exceedance rate on the test jobs (percent)",
    "vgGuideAccept": "paper name: E4 full-step acceptance of steered trajectories, b = 0.9 (percent)",
    "vgGuidePSNR": "paper name: E4 median PSNR steered vs honest image, b = 0.9 (dB)",
    "vgGuideLPIPS": "paper name: E4 median LPIPS steered vs honest image, b = 0.9",
    "vgGuideFlip": "paper name: E4 preference-flip rate (eligible jobs), steered, b = 0.9 (percent)",
    "vgGuideFlipRand": "paper name: E4 preference-flip rate (eligible jobs), random direction, b = 0.9 (percent)",
    "vgFeasibleCells": "paper name: feasible grid points, 'x of y' (PREREG formula)",
    "vgMinBond": "paper name: smallest feasible bond at k = 4, q = 0.05, P = 1, L_H = 0.1, with unit C_job, or infeasible (reason)",
    "vgCommitteeFS": "paper name: honest job false slash, m = 5, worst composition, three-state, k = 4 audit (percent)",
    "vgGreyRate": "paper name: honest jobs sent to the reference (any of k = 4 steps grey), m = 5, worst, three-state (percent)",
    "vgCommitteeMiss": "paper name: max job miss rate over E2b cheats, m = 5, worst, three-state, k = 4 audit (percent)",
    "vgExpRecomp": "paper name: expected single-step recomputations per audited job, k = 4, m = 5, worst, three-state",
    # E5 (W1's results/chain/costs.json; gas incl. withdrawals)
    "vgGasUnaudited": "paper name: E5 execution gas of the unaudited path (normal), SD1.5",
    "vgGasAudited": "paper name: E5 execution gas of the audited path at k = 4 (challenged), SD1.5, excl. blob gas",
    "vgGasAppeal": "paper name: E5 execution gas of the grey-zone appeal path (grey), SD1.5",
    "vgBlobsSD": "paper name: E5 blobs per k = 4 audit, SD1.5",
    "vgBlobsXL": "paper name: E5 blobs per k = 4 audit, SDXL",
    "vgCostPerImage": "paper name: E5 ETH per image, N = 1000, q = 0.05, 10 gwei, 1 gwei blob fee, SD1.5 (lower-bound projection)",
    "vgCostPerImageSingle": "E5 ETH per image, N = 1 (measured), q = 0.05, 10 gwei, 1 gwei blob fee, SD1.5",
    "vgCostPerImageAttest": "E5 ETH per image as vgCostPerImage plus a per-image attestation write (lower-bound projection)",
    # E8 (W1's results/e2e/e2e_results.json)
    "vgDemoOutcome": "paper name: E8 outcome of each end-to-end job (honest, skip-step cheat, grey zone, low-resolution cheat)",
}
# E5 / E8 numbers come from W1's real results (chain/costs.json, e2e/e2e_results.json) in every mode:
# never wrapped in \vgFixtureMark
E5_MACROS = ("vgGasUnaudited", "vgGasAudited", "vgGasAppeal", "vgBlobsSD", "vgBlobsXL", "vgCostPerImage",
             "vgCostPerImageSingle", "vgCostPerImageAttest")
E8_MACROS = ("vgDemoOutcome",)
MACRO_DOCS.update(PAPER_MACRO_DOCS)
_NAME_RE = re.compile(r"^vg[A-Za-z]+$")
assert all(_NAME_RE.match(n) for n in MACRO_DOCS), "macro names must be letters only and start with vg"
PAPER_REF_CELL = {"k": 4, "q": 0.05, "P": 1.0, "L_H": 0.1}  # paper/sections/06_evaluation.tex, E7 paragraph


# ----------------------------------------------------------------------------------------------
# Formatting helpers
# ----------------------------------------------------------------------------------------------
def esc(s) -> str:
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
           "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(rep.get(ch, ch) for ch in str(s))


def num(x):
    """JSON value -> float or None (accepts the "inf" / "nan" strings written by run_all)."""
    if x is None:
        return None
    if isinstance(x, str):
        try:
            return float(x)
        except ValueError:
            return None
    return float(x)


def sci(x, d: int = 2) -> str:
    x = num(x)
    if x is None or math.isnan(x):
        return "n/a"
    if math.isinf(x):
        return r"\ensuremath{\infty}"
    if x == 0:
        return "0"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    if round(m, d) >= 10:
        m, e = m / 10, e + 1
    return rf"\ensuremath{{{m:.{d}f}\times10^{{{e}}}}}"


def pct(x, d: int = 1) -> str:
    x = num(x)
    if x is None or math.isnan(x):
        return "n/a"
    return f"{100 * x:.{d}f}\\%"


def fx(x, d: int = 2) -> str:
    x = num(x)
    if x is None or math.isnan(x):
        return "n/a"
    if math.isinf(x):
        return r"\ensuremath{\infty}"
    return f"{x:.{d}f}"


def ci(c, d: int = 2, f=fx) -> str:
    if not c or c.get("point") is None:
        return "n/a"
    return f"{f(c['point'], d)} [{f(c.get('lo'), d)}, {f(c.get('hi'), d)}]"


def frac(a, b) -> str:
    return "n/a" if a is None or b in (None, 0) else f"{a}/{b}"


def yesno(b) -> str:
    return "n/a" if b is None else ("yes" if b else "no")


def cfg(c) -> str:
    return CONFIG_TEX.get(c, esc(c))


def strat_label(name: str, short: bool = False) -> str:
    """Readable strategy label: 'S1:Lykon/dreamshaper-8' -> 'S1 (dreamshaper-8)', or 'S1' when short."""
    s = str(name)
    if ":" in s:
        k, rest = s.split(":", 1)
        return esc(k) if short else f"{esc(k)} ({esc(rest.split('/')[-1])})"
    return esc(s)


def repo_legend(names) -> str:
    """'S1 = Lykon/dreamshaper-8; distilled = nota-ai/bk-sdm-small' for the names carrying a repo id."""
    pairs = sorted({tuple(str(n).split(":", 1)) for n in names if ":" in str(n)})
    return "; ".join(f"{esc(k)} = \\texttt{{{esc(v)}}}" for k, v in pairs)


def pnum(x, d: int = 1) -> str:
    """Percent value without the % sign (for cells whose header states the unit)."""
    x = num(x)
    return "n/a" if x is None or math.isnan(x) else f"{100 * x:.{d}f}"


def table(name: str, caption: str, label: str, colspec: str, header: list[str], body: list[list[str] | str],
          fixture: bool, source: str = "analysis_results.json", size: str = r"\footnotesize",
          colsep: str = "4pt", arraystretch: float | None = None, fixture_inline: bool = False) -> tuple[str, str]:
    """A bare booktabs tabular (the paper wraps it in its own table environment and caption, see
    paper/main.tex \\vgGenTable). The suggested caption, label and font size are kept as comments;
    fixture data gets a visible first row."""
    lines = [f"% Generated by analysis/make_tables.py from {source}; do not edit by hand.",
             "% Bare tabular: wrap in \\begin{table}...\\end{table} with a caption (see analysis/SCHEMAS.md).",
             f"% Suggested label: {label}; suggested size: {size}",
             "% Suggested caption: " + " ".join(caption.split())]
    if fixture:
        lines.append("% FIXTURE -- synthetic data, NOT experimental results")
    stretch = "" if arraystretch is None else rf"\renewcommand{{\arraystretch}}{{{arraystretch}}}"
    lines += [r"\begingroup" + rf"\setlength{{\tabcolsep}}{{{colsep}}}" + stretch + "%",
              rf"\begin{{tabular}}{{{colspec}}}", r"\toprule"]
    header = list(header)
    if fixture and fixture_inline:  # height-critical table: marker in the header row instead of an extra row
        header[0] = r"\textbf{[FIXTURE]} " + header[0]
    elif fixture:
        lines.append(rf"\multicolumn{{{ncols(colspec)}}}{{c}}{{{FIXTURE_CAPTION.strip()}}} \\ \midrule")
    lines += [" & ".join(header) + r" \\", r"\midrule"]
    for row in body:
        lines.append(row if isinstance(row, str) else " & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"\endgroup", ""]
    return name, "\n".join(lines)


def ncols(colspec: str) -> int:
    """Number of columns of a tabular spec ('rr@{\\quad}rrr' -> 5, 'p{2cm}l' -> 2)."""
    s = re.sub(r"[@!<>]\{(?:[^{}]|\{[^{}]*\})*\}", "", colspec)
    s = re.sub(r"[pmb]\{[^{}]*\}", "p", s)
    return sum(1 for ch in s if ch in "lcrpX")


def placeholder(name: str, caption: str, label: str, reason: str, fixture: bool) -> tuple[str, str]:
    return table(name, f"{caption} (not evaluated: {esc(reason)})", label, "l", ["Status"],
                 [[f"not evaluated: {esc(reason)}"]], fixture)


# ----------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------
def t_gate(R, fx_):
    g = R.get("gate", {})
    a = g.get("analyze", {})
    if not a.get("available"):
        return [placeholder("tab_gate.tex", "GATE (E1) summary", "tab:vg-gate", a.get("reason", "no gate data"), fx_)]
    body = []
    for mk in ("sd15", "sdxl"):
        m = a.get("models", {}).get(mk, {})
        bm, sm = m.get("benign_max") or {}, m.get("swap_min") or {}
        low = lowest_psnr(R, (mk,))
        body.append([MODEL_NAME[mk], f"{sci(bm.get('value'))} ({esc(bm.get('setting', 'n/a'))})",
                     f"{sci(sm.get('value'))} ({strat_label(sm.get('setting', 'n/a'), short=True)})",
                     fx(m.get("ratio")), "n/a" if low is None else f"{fx(low[0], 1)} ({esc(low[2])})",
                     yesno(m.get("per_step_ok"))])
    legend = repo_legend((a.get("models", {}).get(mk, {}).get("swap_min") or {}).get("setting", "") for mk in ("sd15", "sdxl"))
    cap = (f"GATE (E1) summary from \\texttt{{exp/gate\\_run.py analyze}}: largest benign residual, smallest substitution "
           f"residual, their ratio (bar $\\geq 10$), lowest median full-rerun PSNR over benign settings (bar $<30$\\,dB), "
           f"per-step criterion. Verdict: {esc(a.get('verdict', 'n/a'))}." + (f" {legend}." if legend else ""))
    return [table("tab_gate.tex", cap, "tab:vg-gate", "lllrlc",
                  ["Model", "Benign max", "Subst.\\ min", "Ratio", "Min.\\ PSNR (dB)", "Per step"], body, fx_)]


def lowest_psnr(R, models=("sd15", "sdxl")):
    """(median PSNR, model, setting) of the benign setting with the lowest median full-rerun PSNR."""
    best = None
    for mk in models:
        for r in (R.get("gate", {}).get("figures", {}).get(mk) or {}).get("settings", []):
            v = num(r.get("full_psnr_median"))
            if r["group"] == "benign" and v is not None and not math.isnan(v) and (best is None or v < best[0]):
                best = (v, mk, r["setting"])
    return best


def t_gate_settings(R, fx_):
    out = []
    for mk in ("sd15", "sdxl"):
        fd = R.get("gate", {}).get("figures", {}).get(mk, {})
        name = f"tab_gate_settings_{mk}.tex"
        if not fd.get("available"):
            out.append(placeholder(name, f"GATE settings, {MODEL_NAME[mk]}", f"tab:vg-gate-settings-{mk}", "no units", fx_))
            continue
        body = []
        last = None
        for r in fd["settings"]:
            if last is not None and r["group"] != last:
                body.append(r"\midrule")
            last = r["group"]
            s = r["single"]
            body.append([esc(r["group"]), strat_label(r["setting"], short=True), str(r["n_prompts"]), sci(s.get("median")),
                         sci(s.get("max")), fx(r.get("full_psnr_median"), 1), sci(r.get("full_rel_latent_median"))])
        legend = repo_legend(r["setting"] for r in fd["settings"])
        out.append(table(name, f"GATE (E1) per-setting single-step error $r$ and full-rerun deviation (median PSNR, "
                               f"median relative final-latent error), {MODEL_NAME[mk]} (descriptive; the verdict is in "
                               "Table~\\ref{tab:vg-gate})." + (f" {legend}." if legend else ""),
                         f"tab:vg-gate-settings-{mk}", "llrllrl",
                         ["Group", "Setting", "$n$", "Median $r$", "Max $r$", "PSNR", "Latent err."], body, fx_,
                         size=r"\scriptsize"))
    return out


def t_cert(R, fx_):
    e = R.get("e3", {})
    if not e.get("available"):
        return [placeholder("tab_cert.tex", "E3 certification", "tab:vg-cert", e.get("reason", "no E3 data"), fx_)]
    p, s, v, ck = e["primary"], e["sensitivity"], e.get("vae", {}), e.get("tau_check", {})
    rate = p.get("rate") or {}
    srate = s.get("rate") or {}
    body = [
        ["Calibration jobs (both cross directions)", str(e["calibration"].get("n_jobs"))],
        ["Test jobs evaluated / expected", f"{p['n_eval']} / {p.get('n_expected') or 'n/a'}"],
        ["Not evaluated (missing or incomplete)", str(len(p.get("missing_jobs", [])) + p.get("n_incomplete", 0))],
        [r"\midrule False slashes ($c=3$, any step, either direction)", str(p["failures"])],
        [r"Rate $\hat f$", pct(rate.get("rate"), 2)],
        [r"One-sided 95\% upper bound $f_U$", pct(rate.get("upper"), 2)],
        [r"Two-sided 95\% interval", f"[{pct(rate.get('ci_lo'), 2)}, {pct(rate.get('ci_hi'), 2)}]"],
        ["Failing jobs A$>$B / B$>$A", f"{p['per_direction']['A>B']['jobs_failed']} / {p['per_direction']['B>A']['jobs_failed']}"],
        [r"Max $r_s/\tau_s$ (finite)", fx(p.get("max_ratio_finite"), 2)],
        [r"\midrule Sensitivity $c=2$: false slashes / $f_U$", f"{s['failures']} / {pct(srate.get('upper'), 2)}"],
        [r"Same-machine noise floor (max $r_s$)", sci((e["profiles"].get("calib_self") or {}).get("describe", {}).get("max"))],
        [r"\midrule $\tau_{\mathrm{img}}$ (3 $\times$ calib.\ max, 0--255)", fx(v.get("tau_img"), 3)],
        ["Decode exceedances (jobs)", frac(len(v.get("exceed_jobs", [])) if v.get("available") else None, v.get("n_test_jobs"))],
        [r"\midrule $\tau$ table digest", r"\texttt{" + esc(str(ck.get("digest") or "n/a")[:16]) + "}"],
        ["Hash check", esc(ck.get("status", "n/a"))],
    ]
    if not e.get("valid", True):
        body.insert(0, [r"\textbf{INVALID}", esc(e.get("invalid_reason"))])
    return [table("tab_cert.tex", "E3: main-tier (R*) false-slash certification, SD1.5 fp16, machines A$\\leftrightarrow$B.",
                  "tab:vg-cert", "lr", ["Quantity", "Value"], body, fx_)]


def t_tau(R, fx_):
    e = R.get("e3", {})
    if not e.get("available"):
        return [placeholder("tab_tau.tex", "E3 tolerance table", "tab:vg-tau", e.get("reason", "no E3 data"), fx_)]
    tau, M = [num(x) for x in e["tau"]], [num(x) for x in e["M"]]
    finite = [t for t in tau if t is not None and math.isfinite(t) and t > 0]
    ex = int(math.floor(math.log10(max(finite)))) if finite else 0
    sc = 10.0 ** ex
    T = len(tau)
    rows_n = math.ceil(T / 3)
    body = []
    for i in range(rows_n):
        cells = []
        for g in range(3):
            s = i + g * rows_n
            if s < T:
                cells += [str(s + 1), fx(M[s] / sc if M[s] is not None else None, 3), fx(tau[s] / sc if tau[s] is not None else None, 3)]
            else:
                cells += ["", "", ""]
        body.append(cells)
    hdr = []
    for _ in range(3):
        hdr += ["$s$", "$M_s$", r"$\tau_s$"]
    return [table("tab_tau.tex", f"E3 per-step tolerance $\\tau_s = {fx(e['c'], 0)}\\,M_s$ (values $\\times 10^{{{ex}}}$); "
                                 f"$M_s$ is the calibration maximum over both cross directions.",
                  "tab:vg-tau", "rrr@{\\quad}rrr@{\\quad}rrr", hdr, body, fx_)]


def t_matrix(R, fx_):
    out = []
    for mk in ("sd15", "sdxl"):
        e = R.get("e2", {}).get(mk, {})
        name = f"tab_matrix_{mk}.tex"
        if not e.get("available"):
            out.append(placeholder(name, f"E2 acceptance matrix, {MODEL_NAME[mk]}", f"tab:vg-matrix-{mk}",
                                   e.get("reason", "no E2 data"), fx_))
            continue
        rows = {(r["producer"], r["verifier"]): r for r in e["pairs"]}
        prods = [p for p in CONFIG_TEX if any(k[0] == p for k in rows)]
        vers = [v for v in CONFIG_TEX if any(k[1] == v for k in rows)]
        p99s = [num(r["raw"]["p99"]) for r in e["pairs"] if num(r["raw"]["p99"]) not in (None, 0)
                and math.isfinite(num(r["raw"]["p99"]))]
        ex = int(math.floor(math.log10(max(p99s)))) if p99s else 0
        body = []
        for p in prods:
            cells = [cfg(p)]
            for v in vers:
                r = rows.get((p, v))
                if r is None:
                    cells.append("--")
                elif e.get("has_tau"):
                    a = r["acceptance"]
                    cells.append(f"{a['accepted']}/{a['n_eval']} ({fx(r['ratio']['max'], 2)})")
                else:
                    p99 = num(r["raw"]["p99"])
                    cells.append(fx(None if p99 is None else p99 / 10.0 ** ex, 3))
            body.append(cells)
        if e.get("has_tau"):
            cap = (f"E2 precision acceptance matrix, {MODEL_NAME[mk]}: accepted jobs / jobs under a full-step audit "
                   r"with the E3 table $\tau_s$, and (max $r_s/\tau_s$). Rows: producer, columns: verifier.")
        else:
            cap = (f"E2 residual matrix, {MODEL_NAME[mk]}: p99 of $r_s$ ($\\times 10^{{{ex}}}$) per producer (rows) and "
                   r"verifier (columns). No tolerance table exists for this model (E3 calibrates SD1.5 only).")
        out.append(table(name, cap, f"tab:vg-matrix-{mk}", "l" + "c" * len(vers),
                         ["Prod.\\,$\\backslash$\\,ver."] + [cfg(v) for v in vers], body, fx_))
    return out


def t_matrix_stats(R, fx_):
    out = []
    for mk in ("sd15", "sdxl"):
        e = R.get("e2", {}).get(mk, {})
        name = f"tab_matrix_stats_{mk}.tex"
        if not e.get("available"):
            out.append(placeholder(name, f"E2 pair statistics, {MODEL_NAME[mk]}", f"tab:vg-matrix-stats-{mk}",
                                   e.get("reason", "no E2 data"), fx_))
            continue
        body = []
        for r in e["pairs"]:
            raw, rat = r["raw"], r.get("ratio") or {}
            acc = r.get("acceptance") or {}
            body.append([cfg(r["producer"]), cfg(r["verifier"]), sci(raw.get("max"), 1), sci(raw.get("p99"), 1),
                         sci(raw.get("median"), 1), fx(rat.get("max")), fx(rat.get("p99")), fx(rat.get("median")),
                         frac(acc.get("accepted"), acc.get("n_eval")), str(r.get("n_nonfinite", 0))])
        out.append(table(name, f"E2 per-pair residual statistics, {MODEL_NAME[mk]} ($r_s$ = single-step rel\\_eps; "
                               r"ratios to the E3 $\tau_s$; NF = non-finite residuals).",
                         f"tab:vg-matrix-stats-{mk}", "llllllllrr",
                         ["Prod.", "Ver.", "max $r$", "p99 $r$", "med. $r$", r"max $r/\tau$", r"p99 $r/\tau$",
                          r"med. $r/\tau$", "Acc.", "NF"], body, fx_, size=r"\scriptsize", colsep="2.5pt"))
    return out


def t_split(R, fx_):
    e = R.get("e2", {}).get("sd15", {})
    if not e.get("available") or not e.get("split"):
        return [placeholder("tab_split.tex", "E2 verdict split", "tab:vg-split", e.get("reason", "no tau table"), fx_)]
    pw = {(r["v1"], r["v2"]): r for r in e["split"]["pairwise"]}
    vers = [v for v in CONFIG_TEX if any(v in k for k in pw)]
    body = []
    for i, a in enumerate(vers[:-1]):
        cells = [cfg(a)]
        for j, b in enumerate(vers[1:], start=1):
            r = pw.get((a, b)) or pw.get((b, a))
            cells.append(pct(r["rate"]) if (r and j > i) else "")
        body.append(cells)
    ov = e["split"]["overall"]
    anyd = e["split"]["any_disagreement"]
    cap = (r"E2 verdict-split rate, SD1.5: share of (trajectory, step) cells on which two verifier configurations "
           rf"disagree under $\tau_s$ (all six producers). Overall {pct(ov['rate'])}; cells with any disagreement "
           rf"{pct(anyd['rate'])}.")
    return [table("tab_split.tex", cap, "tab:vg-split", "l" + "c" * (len(vers) - 1),
                  [""] + [cfg(v) for v in vers[1:]], body, fx_)]


def t_e2b(R, fx_):
    e = R.get("e2", {}).get("sd15", {})
    rows = e.get("cheats") or []
    if not rows:
        return [placeholder("tab_e2b.tex", "E2b cheat detection", "tab:vg-e2b", e.get("reason", "no E2b data"), fx_)]
    vers = [v for v in CONFIG_TEX if any(r["verifier"] == v for r in rows)]
    cheats = sorted({r["cheat"] for r in rows})
    by = {(r["cheat"], r["verifier"]): r for r in rows}
    body = [[strat_label(a)] + [pct(by[(a, v)]["step_rate"]) if (a, v) in by else "--" for v in vers] for a in cheats]
    nf = sum(r["nonfinite_detected"] for r in rows)
    return [table("tab_e2b.tex", "E2b step-level detection rate of the GATE cheat trajectories (SD1.5, first prompts, "
                                 rf"generated on A under R) per verifier configuration, against $\tau_s$. "
                                 rf"Non-finite residuals counted as detected: {nf}.",
                  "tab:vg-e2b", "l" + "c" * len(vers), ["Cheat"] + [cfg(v) for v in vers], body, fx_)]


def t_steer(R, fx_):
    e = R.get("e4", {})
    if not e.get("available"):
        return [placeholder("tab_guidance.tex", "E4 steering", "tab:vg-guidance", e.get("reason", "no E4 data"), fx_)]
    body = []
    for a in sorted(e["arms"], key=lambda a: (a["mode"] != "steer", a["budget"])):
        acc = a.get("acceptance") or {}
        fl = a["flip"]
        lp = a["lpips"]
        body.append([esc(a["mode"]), fx(a["budget"]), frac(acc.get("accepted"), acc.get("n")),
                     ci(a["psnr"], 1), "n/a" if lp.get("n", 0) == 0 else fx(lp["point"], 3),
                     ci(a["d_margin"], 3), frac(fl["flips"], fl["eligible"])])
    body.append(r"\midrule")
    for c in e.get("comparison", []):
        d = c["d_margin_steer_minus_random"]
        body.append([r"steer$-$rand.", fx(c["budget"]), "", "", "", ci(d, 3), f"{c['flips_steer']} vs {c['flips_random']}"])
    cap = (r"E4 within-tolerance greedy steering (SD1.5, R*, generated on A, full-step re-check on B; greedy lower bound). "
           r"Acc.: accepted / jobs under $\tau_s$; PSNR and LPIPS against the honest image; $\Delta$margin: change of "
           r"$\mathrm{sim}(\cdot,\mathrm{tgt})-\mathrm{sim}(\cdot,\mathrm{src})$ (CLIP ViT-L/14), median [bootstrap 95\% CI "
           r"over jobs]; flips among jobs whose honest image prefers the source prompt.")
    return [table("tab_guidance.tex", cap, "tab:vg-guidance", "lrrllll",
                  ["Arm", "$b$", "Acc.", "PSNR (dB)", "LPIPS", r"$\Delta$margin", "Flips"], body, fx_)]


def t_savings(R, fx_):
    b = R.get("bond", {})
    if not b.get("available"):
        return [placeholder("tab_savings.tex", "E7 strategy savings", "tab:vg-savings", b.get("reason", "no data"), fx_)]
    body = []
    order = {"saving": 0, "fake": 1, "content": 2, "unknown": 3}
    for k, s in sorted(b["savings"].items(), key=lambda kv: (order.get(kv[1]["category"], 9), kv[0])):
        body.append([strat_label(s.get("name", k)), esc(s["category"]), pct(s.get("S_hat")), pct(s.get("S_U")),
                     esc(s.get("source", ""))])
    return [table("tab_savings.tex", r"E7 net saving $S_a = 1 - C_a/C_{\mathrm{job}}$ per strategy, from the E0 smoke "
                                     r"timing (seconds per CFG call $\times$ calls per job, relative to the honest job). "
                                     r"This is a single measurement without confidence interval, so $S_{a,U}=S_a$; fake "
                                     r"int8 and content manipulation have $S_a=0$ by definition.",
                  "tab:vg-savings", "lllll", ["Strategy", "Category", r"$S_a$", r"$S_{a,U}$", "Source"], body, fx_)]


def t_detect(R, fx_):
    b = R.get("bond", {})
    if not b.get("available"):
        return [placeholder("tab_detect.tex", "E7 detection", "tab:vg-detect", b.get("reason", "no data"), fx_)]
    body = []
    for k, d in sorted(b["detection"].items(), key=lambda kv: (kv[1]["category"], kv[0])):
        dirs = d["directions"]
        nj = "/".join(str(dirs[x]["n_jobs"]) if x in dirs else "--" for x in ("A", "B"))
        da = dirs.get("A") or next(iter(dirs.values()))
        body.append([strat_label(k), esc(d["category"]), nj, f"{da['d_min']}/{da['d_median']:g}/{da['d_max']}"] +
                    [fx(d["p_L"][str(kk)]) for kk in (1, 2, 4, 8)])
    return [table("tab_detect.tex", r"E7 detection inputs: rejectable steps $d_a$ under the E3 $\tau_s$ (min/median/max "
                                    r"over jobs, direction A) and $p_{a,L}(k)$, the type-1 quantile over jobs of "
                                    rf"$1-\binom{{T-d}}{{k}}/\binom{{T}}{{k}}$ at level $\alpha/K$ = {sci(b['level_each'], 1)} "
                                    rf"(joint family of $K={b['family_size']}$: $f_U$, $p_{{a,L}}$ per strategy and "
                                    r"recompute direction, $S_{a,U}$ per compute-saving strategy), minimum over the "
                                    r"available directions A and B. Jobs: A/B.",
                  "tab:vg-detect", "llrrrrrr", ["Strategy", "Category", "Jobs", r"$d_a$", "$k=1$", "$k=2$", "$k=4$", "$k=8$"],
                  body, fx_)]


REASON_MARK = {"p_le_f": r"$\times$", "empty_interval": r"$\emptyset$", "honest_loss_budget": "L",
               "missing_input": "?"}


def _bond_grid_table(name, label, cells, b, fx_, variant):
    combos = [(0.0, 0.01), (0.0, 0.1), (1.0, 0.01), (1.0, 0.1)]
    idx = {(c["k"], c["q"], c["P"], c["L_H"]): c for c in cells}
    body = []
    for k in (1, 2, 4, 8):
        for q in (0.01, 0.05, 0.1, 0.2, 1.0):
            row = [str(k), fx(q, 2)]
            for P, LH in combos:
                c = idx.get((k, q, P, LH))
                row.append("n/a" if c is None else (fx(c["B_min"]) if c["feasible"] else REASON_MARK.get(c["reason"], "?")))
            body.append(row)
        if k != 8:
            body.append(r"\midrule")
    fu = b["f_U"]
    cap = (rf"E7 smallest feasible bond $B$ (units of $C_{{\mathrm{{job}}}}$), {variant}; $f_U={pct(fu, 2)}$ "
           rf"(Clopper--Pearson at $\alpha/K$ = {sci(b['level_each'], 1)}). "
           r"$\times$: some compute-saving strategy has $p_{a,L}\le f_U$ (no bond deters it); $\emptyset$: empty "
           r"interval; L: upper end below 0; ?: missing input.")
    hdr = ["$k$", "$q$"] + [rf"$P{{=}}{P:g}$, $L_H{{=}}{LH:g}$" for P, LH in combos]
    return table(name, cap, label, "rrcccc", hdr, body, fx_)


def t_bond(R, fx_):
    b = R.get("bond", {})
    if not b.get("available"):
        return [placeholder("tab_bond.tex", "E7 bond region", "tab:vg-bond", b.get("reason", "no data"), fx_),
                placeholder("tab_bond_literal.tex", "E7 bond region (appendix sensitivity)", "tab:vg-bond-literal",
                            b.get("reason", "no data"), fx_)]
    return [_bond_grid_table("tab_bond.tex", "tab:vg-bond", b["grid"], b, fx_,
                             r"preregistered condition $S_{a,U}/(q\,p_{a,L}-q\,f_U)-P \le B \le L_H/(q\,f_U)-P$"),
            _bond_grid_table("tab_bond_literal.tex", "tab:vg-bond-literal", b["grid_literal"], b, fx_,
                             r"appendix sensitivity only: earlier draft with the unscaled $f_U$, "
                             r"$S_{a,U}/(q\,p_{a,L}-f_U)-P \le B \le L_H/f_U-P$ (not the preregistered primary)")]


def t_content(R, fx_):
    b = R.get("bond", {})
    if not b.get("available") or not b.get("content"):
        return [placeholder("tab_bond_content.tex", "E7 content strategies", "tab:vg-bond-content",
                            b.get("reason", "no content strategies"), fx_)]
    idx = {(c["key"], c["k"], c["q"]): c for c in b["content"]}
    keys = sorted({c["key"] for c in b["content"]})
    body = []
    for key in keys:
        row = [strat_label(key)]
        for q in (0.2, 1.0):
            for k in (1, 2, 4, 8):
                c = idx.get((key, k, q))
                row.append("n/a" if c is None else (fx(c["multiplier"]) if c["feasible"] else r"$\times$"))
        body.append(row)
    hdr = ["Strategy"] + [f"$k{{=}}{k}$" for k in (1, 2, 4, 8)] * 2
    cap = (r"E7 strategies without compute savings: bond needed to deter an external gain $G$ is "
           r"$B \ge m\,G - P$ with multiplier $m = 1/(q\,p_{a,L}(k) - q\,f_U)$; left block $q=0.2$, right block $q=1$. "
           r"$\times$: $p_{a,L}\le f_U$, no bond suffices.")
    return [table("tab_bond_content.tex", cap, "tab:vg-bond-content", "l" + "r" * 8, hdr, body, fx_)]


def t_committee(R, fx_):
    c = R.get("committee", {})
    if not c.get("available"):
        return [placeholder("tab_committee.tex", "E7 committee", "tab:vg-committee", c.get("reason", "no data"), fx_),
                placeholder("tab_committee_miss.tex", "E7 committee miss rates", "tab:vg-committee-miss",
                            c.get("reason", "no data"), fx_)]
    T = str(c["T"])
    body, body2 = [], []
    cheats = sorted({a for r in c["rows"] for a in r["cheats"]})
    last = None
    for r in c["rows"]:
        if last is not None and r["composition"] != last:
            body.append(r"\midrule")
            body2.append(r"\midrule")
        last = r["composition"]
        h = r["honest"]
        lab = [esc(r["composition"]), str(r["m"]), esc(r["rule"].replace("_", "-"))]
        body.append(lab + [pnum(h["step_false_slash"]["point"], 2), ci(h["job_false_slash"]["4"], 1, pnum),
                           ci(h["job_false_slash"][T], 1, pnum), pnum(h["grey_rate"]["point"], 1),
                           fx(h["recomputations_per_step"], 2)])
        body2.append(lab + [pnum(r["cheats"][a]["step_miss"]["point"], 1) for a in cheats])
    cap = (rf"E7 committee simulation (SD1.5, pool of the six E2 verifier configurations, reference {cfg(c['reference'])}, "
           rf"worst configuration {cfg(c['worst_config'])}; same configuration $\Rightarrow$ same residual). Honest R* "
           r"trajectories: false slash per step and per job for a $k$-step audit ($k=4$ and full audit), grey-zone rate, "
           r"expected recomputations per audited step; rates in percent, bootstrap 95\% CI over jobs.")
    cap2 = (r"E7 committee simulation: step-level miss rate in percent (share of cheat-trajectory steps passed) "
            r"per E2b cheat.")
    return [table("tab_committee.tex", cap, "tab:vg-committee", "lrlrllrr",
                  ["Comp.", "$m$", "Rule", "FS/step", "FS job ($k{=}4$)", "FS job (full)", "Grey", "Recomp."],
                  body, fx_, size=r"\scriptsize", colsep="3pt"),
            table("tab_committee_miss.tex", cap2, "tab:vg-committee-miss", "lrl" + "r" * len(cheats),
                  ["Comp.", "$m$", "Rule"] + [strat_label(a) for a in cheats], body2, fx_, size=r"\scriptsize")]


COST_PATHS = (("normal", "unaudited"), ("challenged_k4", "audited"), ("appeal", "appeal"), ("grey", "grey zone"),
              ("fail_accepted", "failed, accepted"), ("response_timeout", "response timeout"),
              ("unrevealed", "not revealed"), ("arbiter_timeout", "arbiter timeout"))
PRICES = ((1, 1), (1, 10 ** 9), (1, 10 ** 10), (10, 1), (10, 10 ** 9), (10, 10 ** 10), (30, 1), (30, 10 ** 9),
          (30, 10 ** 10))
REF_PRICE = (10, 10 ** 9)  # 10 gwei execution gas, 1 gwei blob base fee (paper reference scenario)


def gas(x) -> str:
    return "n/a" if x is None else f"{int(x):,}".replace(",", "{,}")


def blob_fee(wei: int) -> str:
    return {1: "1 wei", 10 ** 9: "1 gwei", 10 ** 10: "10 gwei"}.get(int(wei), f"{wei} wei")


def meth(x, d: int = 3) -> str:
    """ETH -> milli-ETH with d significant digits (compact table cells)."""
    x = num(x)
    return "n/a" if x is None else f"{1000 * x:.{d}g}"


def _amort(e5, mk, N, q, price):
    for r in e5["amortized"].get(mk, []):
        if r["N"] == N and abs(r["q"] - q) < 1e-12 and (r["exec_gwei"], r["blob_fee_wei"]) == price:
            return r
    return None


FLOOR_NOTE = (r"$^\ast$Blob base fee below the EIP-7918 floor (about 1/16 of the execution base fee): not reachable on "
              r"mainnet, comparison only.")
LOWER_BOUND_NOTE = (r"$^\dagger$Lower-bound projection: no batch commitment is implemented; it assumes one shared post, "
                    r"accept, commit, settle and withdraw per batch plus the measured audit increment per audited job.")


def _below_floor(e5, mk, price) -> bool:
    return any(r.get("below_eip7918_floor") for r in e5["amortized"].get(mk, [])
               if (r["exec_gwei"], r["blob_fee_wei"]) == price)


def t_cost(R, fx_):
    """E5 tables from W1's real results/chain/costs.json. The data are a real CPU measurement on a local chain,
    so these tables carry no FIXTURE mark even in --fixtures mode (unless the cost file itself is a fixture)."""
    e5 = R.get("e5", {})
    fx_ = bool(e5.get("fixture"))
    if not e5.get("available"):
        reason = e5.get("reason", "no chain cost data")
        return [placeholder("tab_cost.tex", "E5 on-chain cost", "tab:vg-cost", reason, fx_),
                placeholder("tab_cost_prices.tex", "E5 cost at the price grid", "tab:vg-cost-prices", reason, fx_),
                placeholder("tab_cost_batch.tex", "E5 amortised cost", "tab:vg-cost-batch", reason, fx_)]
    paths = {mk: {r["job"]: r for r in rows} for mk, rows in e5["paths"].items()}
    body = []
    for job, label in COST_PATHS:
        sd, xl = paths.get("sd15", {}).get(job), paths.get("sdxl", {}).get(job)
        if sd is None and xl is None:
            continue
        body.append([esc(label), esc((sd or xl)["outcome"].lower().replace("_", " ")),
                     gas(sd and sd["gas_total"]), str(sd["blobs_total"]) if sd else "n/a",
                     gas(xl and xl["gas_total"]), str(xl["blobs_total"]) if xl else "n/a",
                     str(sd["blocks"]) if sd else "n/a"])
    rep = paths.get("sd15", {}).get("challenged_k4_repeat")
    rep_txt = (rf" Audited-path gas depends on the sampled steps (SD1.5 repeat with other steps: {gas(rep['gas_total'])} "
               rf"gas, {rep['blobs_total']} blobs)." if rep else "")
    cap = (r"E5 on-chain cost per lifecycle path on a local anvil chain with real blob transactions "
           r"(W1, \texttt{results/chain/costs.json}): outcome, execution gas including withdrawals and blobs at $k=4$ "
           r"for SD1.5 and SDXL, and blocks from posting to settlement (SD1.5). ``Not revealed'': the provider skips "
           r"the reveal step and is slashed." + rep_txt)
    t1 = table("tab_cost.tex", cap, "tab:vg-cost", "llrrrrr",
               ["Path", "Outcome", "Gas SD1.5", "Blobs", "Gas SDXL", "Blobs", "Blocks"], body, fx_, size=r"\scriptsize",
               colsep="3pt", arraystretch=0.9, fixture_inline=True)
    bodyp = []
    for price in PRICES:
        floor = _below_floor(e5, "sd15", price) or _below_floor(e5, "sdxl", price)
        cells = [f"{price[0]} gwei", blob_fee(price[1]) + (r"$^\ast$" if floor else "")]
        for mk, Ns in (("sd15", (1, 100, 1000)), ("sdxl", (1, 100, 1000))):
            for N in Ns:
                r = _amort(e5, mk, N, 0.05, price)
                cells.append(meth(r["eth_per_image"]) if r else "n/a")
        bodyp.append(cells)
    capp = (r"E5 cost per image in milli-ETH at the preregistered price grid (execution gas price $\times$ blob base fee), "
            r"audit rate $q=0.05$, batch size $N$. " + FLOOR_NOTE + " " + LOWER_BOUND_NOTE)
    tp = table("tab_cost_prices.tex", capp, "tab:vg-cost-prices", "llrrrrrr",
               ["Gas", "Blob fee", "SD $N{=}1$", r"SD $100^\dagger$", r"SD $1000^\dagger$", "XL $N{=}1$",
                r"XL $100^\dagger$", r"XL $1000^\dagger$"], bodyp, fx_, size=r"\scriptsize", colsep="3pt")
    body2 = []
    for mk in ("sd15", "sdxl"):
        for N, key, lab in ((1, "eth_per_image", "1"), (100, "eth_per_image", r"100$^\dagger$"),
                            (1000, "eth_per_image", r"1000$^\dagger$"),
                            (100, "eth_per_image_with_attestation", r"100$^\dagger$ + attest."),
                            (1000, "eth_per_image_with_attestation", r"1000$^\dagger$ + attest.")):
            row = [MODEL_NAME[mk], lab]
            for q in (0.01, 0.05, 0.1, 0.2, 1.0):
                r = _amort(e5, mk, N, q, REF_PRICE)
                row.append(meth(r.get(key)) if r and r.get(key) is not None else "n/a")
            body2.append(row)
        if mk == "sd15":
            body2.append(r"\midrule")
    cap2 = (r"E5 cost per image (milli-ETH) at 10\,gwei execution gas and 1\,gwei blob base fee, by batch size $N$ and "
            r"audit rate $q$; ``+ attest.'' adds a separate per-image attestation write. " + LOWER_BOUND_NOTE)
    t2 = table("tab_cost_batch.tex", cap2, "tab:vg-cost-batch", "llrrrrr",
               ["Model", "$N$"] + [f"$q{{=}}{q:g}$" for q in (0.01, 0.05, 0.1, 0.2, 1.0)], body2, fx_)
    return [t1, tp, t2]


TABLES = (t_gate, t_gate_settings, t_cert, t_tau, t_matrix, t_matrix_stats, t_split, t_e2b, t_steer, t_savings,
          t_detect, t_bond, t_content, t_committee, t_cost)


# ----------------------------------------------------------------------------------------------
# numbers.tex
# ----------------------------------------------------------------------------------------------
def build_macros(R: dict) -> dict:
    v: dict = {}
    fixture = bool(R.get("meta", {}).get("fixture"))
    v["vgDataStatus"] = "FIXTURE" if fixture else "RESULTS"
    a = R.get("gate", {}).get("analyze", {})
    if a.get("available"):
        v["vgGateVerdict"] = esc(a.get("verdict"))
        v["vgGateCondTwo"] = "holds" if a.get("condition2") else "does not hold"
        for mk, tag in MODEL_TAG.items():
            m = a.get("models", {}).get(mk, {})
            v[f"vgSepRatio{tag}"] = fx(m.get("ratio"))
            v[f"vgBenignMax{tag}"] = sci((m.get("benign_max") or {}).get("value"))
            v[f"vgSwapMin{tag}"] = sci((m.get("swap_min") or {}).get("value"))
            v[f"vgPerStepOk{tag}"] = yesno(m.get("per_step_ok"))
    e = R.get("e3", {})
    if e.get("available"):
        p, s = e["primary"], e["sensitivity"]
        rate, srate = p.get("rate") or {}, s.get("rate") or {}
        v.update(vgCertNCalib=str(e["calibration"].get("n_jobs")), vgCertNTest=str(p["n_eval"]),
                 vgCertNMissing=str(len(p.get("missing_jobs", [])) + p.get("n_incomplete", 0)),
                 vgCertFailures=str(p["failures"]), vgFHat=pct(rate.get("rate"), 2), vgFUpper=pct(rate.get("upper"), 2),
                 vgFUpperRaw=fx(rate.get("upper"), 5), vgFCILow=pct(rate.get("ci_lo"), 2), vgFCIHigh=pct(rate.get("ci_hi"), 2),
                 vgCertFailuresAB=str(p["per_direction"]["A>B"]["jobs_failed"]),
                 vgCertFailuresBA=str(p["per_direction"]["B>A"]["jobs_failed"]),
                 vgTauC=fx(e["c"], 0), vgTauCSens=fx(e["c_sens"], 0), vgCertFailuresCTwo=str(s["failures"]),
                 vgFUpperCTwo=pct(srate.get("upper"), 2),
                 vgTauMin=sci(min(num(t) for t in e["tau"])), vgTauMax=sci(max(num(t) for t in e["tau"])),
                 vgTauDigest=r"\texttt{" + esc(str(e["tau_check"].get("digest") or "n/a")[:16]) + "}",
                 vgTauCheck=esc(e["tau_check"].get("status")),
                 vgSelfNoiseMax=sci((e["profiles"].get("calib_self") or {}).get("describe", {}).get("max")),
                 vgCertMaxRatio=fx(p.get("max_ratio_finite")))
        va = e.get("vae", {})
        if va.get("available"):
            vr = va.get("rate") or {}
            v.update(vgTauImg=fx(va["tau_img"], 3), vgVaeExceed=str(len(va["exceed_jobs"])),
                     vgVaeExceedRate=pct(vr.get("rate"), 2), vgVaeUpper=pct(vr.get("upper"), 2))
    for mk, tag in MODEL_TAG.items():
        m = R.get("e2", {}).get(mk, {})
        if not m.get("available"):
            continue
        v[f"vgMatrixJobs{tag}"] = str(len(m.get("jobs", [])))
        if mk == "sd15" and m.get("has_tau"):
            rows = {(r["producer"], r["verifier"]): r for r in m["pairs"]}
            cross = [rows[k] for k in (("A_fp16", "B_fp16"), ("B_fp16", "A_fp16")) if k in rows]
            if cross:
                v["vgAccRstarCrossSDOneFive"] = pct(min(r["acceptance"]["rate"] for r in cross))
                v["vgMaxRatioRstarCrossSDOneFive"] = fx(max(num(r["ratio"]["max"]) for r in cross))
            bf = [r for r in m["pairs"] if r["involves_bf16"] and r["acceptance"].get("rate") is not None]
            if bf:
                v["vgAccBfSixteenMinSDOneFive"] = pct(min(r["acceptance"]["rate"] for r in bf))
            v["vgBfSixteenSupportedSDOneFive"] = yesno(m.get("bf16", {}).get("supported"))
            v["vgSplitRateSDOneFive"] = pct(m["split"]["overall"]["rate"])
            v["vgSplitRateRstarSDOneFive"] = pct(m["rstar_split"]["overall"]["rate"])
            det = {}
            for r in m.get("cheats", []):
                det.setdefault(str(r["cheat"]).split(":")[0], []).append(r["step_rate"])
            for key, mac in (("S1", "vgEtwobDetSOne"), ("lcm_lora_0.5", "vgEtwobDetLcm"), ("int8", "vgEtwobDetIntEight"),
                             ("skip_even", "vgEtwobDetSkip")):
                if key in det:
                    v[mac] = pct(min(det[key]))
        if mk == "sdxl":
            rows = {(r["producer"], r["verifier"]): r for r in m["pairs"]}
            cross = [rows[k] for k in (("A_fp16", "B_fp16"), ("B_fp16", "A_fp16")) if k in rows]
            if cross:
                v["vgPNinetyNineRstarCrossSDXL"] = sci(max(num(r["raw"]["p99"]) for r in cross))
    e4 = R.get("e4", {})
    if e4.get("available"):
        arms = {(a["mode"], a["budget"]): a for a in e4["arms"]}
        v["vgSteerJobs"] = str(max(a["n_jobs"] for a in e4["arms"]))
        st = [a for a in e4["arms"] if a["mode"] == "steer"]
        if st:
            v["vgSteerEligible"] = str(st[0]["flip"]["eligible"])
        for bval, btag in BUDGET_TAG.items():
            for mode, mtag in (("steer", "Steer"), ("random", "Rand")):
                a = arms.get((mode, bval))
                if not a:
                    continue
                v[f"vg{mtag}Acc{btag}"] = pct((a.get("acceptance") or {}).get("rate"))
                v[f"vg{mtag}Flip{btag}"] = pct(((a["flip"].get("rate_eligible")) or {}).get("rate"))
            a = arms.get(("steer", bval))
            if a:
                v[f"vgSteerPsnr{btag}"] = fx(a["psnr"]["point"], 1)
                v[f"vgSteerMargin{btag}"] = fx(a["d_margin"]["point"], 3)
                v[f"vgSteerMarginLo{btag}"] = fx(a["d_margin"]["lo"], 3)
                v[f"vgSteerMarginHi{btag}"] = fx(a["d_margin"]["hi"], 3)
        for c in e4.get("comparison", []):
            if c["budget"] == 0.9:
                v["vgSteerMinusRandMarginBNinety"] = fx(c["d_margin_steer_minus_random"]["point"], 3)
    b = R.get("bond", {})
    if b.get("available"):
        v.update(vgBondFamilySize=str(b["family_size"]), vgBondLevelEach=sci(b["level_each"]),
                 vgBondFUpper=pct(b["f_U"], 2), vgBondFeasibleCells=str(b["n_feasible"]),
                 vgBondTotalCells=str(b["n_cells"]),
                 vgBondLiteralFeasibleCells=str(sum(1 for c in b["grid_literal"] if c["feasible"])))
        for P, LH, mac in ((0.0, 0.01, "vgBondFeasPZeroLHOne"), (0.0, 0.1, "vgBondFeasPZeroLHTen"),
                           (1.0, 0.01, "vgBondFeasPOneLHOne"), (1.0, 0.1, "vgBondFeasPOneLHTen")):
            v[mac] = str(sum(1 for c in b["grid"] if c["feasible"] and c["P"] == P and c["L_H"] == LH))
        mf = b.get("min_feasible")
        v["vgBondMin"] = fx(mf["B_min"]) if mf else "infeasible"
        v["vgBondMinCell"] = (rf"\ensuremath{{k={mf['k']},\ q={mf['q']:g},\ P={mf['P']:g},\ L_H={mf['L_H']:g}}}"
                              if mf else "none")
        sv = b["savings"]
        for key, mac in (("skip_even", "Skip"), ("distilled", "Distilled")):
            if key in sv:
                v[f"vgSave{mac}"] = pct(sv[key].get("S_hat"))
                v[f"vgSave{mac}Upper"] = pct(sv[key].get("S_U"))
        for key, mac in (("skip_even", "Skip"), ("int8", "IntEight")):
            if key in b["detection"]:
                for k in (1, 2, 4, 8):
                    v[f"vgPLow{mac}K{NUM_WORD[k]}"] = fx(b["detection"][key]["p_L"][str(k)])
        for c in b.get("content", []):
            if c["key"] == "S1" and c["k"] == 4 and c["q"] == 1.0:
                v["vgContentMultSOneKFour"] = fx(c["multiplier"]) if c["feasible"] else "infeasible"
        und = sorted({c["key"] for c in b.get("content", []) if c["k"] == 8 and c["q"] == 1.0 and not c["feasible"]})
        v["vgContentUndeterrable"] = str(len(und))
        v["vgContentUndeterrableList"] = ", ".join(esc(u) for u in und) if und else "none"
    c = R.get("committee", {})
    if c.get("available"):
        v["vgCommWorst"] = cfg(c["worst_config"])
        T = str(c["T"])
        rows = {(r["composition"], r["m"], r["rule"]): r for r in c["rows"]}
        for comp, ctag in (("uniform", "Uniform"), ("worst", "Worst")):
            for rule, rtag in (("median", "Median"), ("three_state", "ThreeState")):
                for m in (1, 3, 5, 7):
                    r = rows.get((comp, m, rule))
                    if r:
                        v[f"vgCommFS{ctag}{rtag}M{NUM_WORD[m]}"] = pct(r["honest"]["job_false_slash"][T]["point"], 2)
        for m in (1, 3, 5, 7):
            r = rows.get(("uniform", m, "three_state"))
            if r:
                v[f"vgCommGreyUniformM{NUM_WORD[m]}"] = pct(r["honest"]["grey_rate"]["point"], 2)
                v[f"vgCommRecompUniformM{NUM_WORD[m]}"] = fx(r["honest"]["recomputations_per_step"], 3)
            for rule, rtag in (("median", "Median"), ("three_state", "ThreeState")):
                r = rows.get(("uniform", m, rule))
                if r and "int8" in r["cheats"]:
                    v[f"vgCommMissIntEight{rtag}M{NUM_WORD[m]}"] = pct(r["cheats"]["int8"]["step_miss"]["point"], 1)
    v.update(paper_macros(R, v))
    unknown = set(v) - set(MACRO_DOCS)
    if unknown:
        raise KeyError(f"macros missing from MACRO_DOCS: {sorted(unknown)}")
    return v


REASON_TEXT = {"p_le_f": "infeasible (detection below false-slash bound)", "empty_interval": "infeasible (empty interval)",
               "honest_loss_budget": "infeasible (honest-loss budget)", "missing_input": "not evaluated (missing input)"}


def paper_macros(R: dict, v: dict) -> dict:
    """Values for the macro names used in the paper draft (PAPER_MACRO_DOCS)."""
    p = {}
    alias = {"vgSepRatioSD": "vgSepRatioSDOneFive", "vgSepRatioXL": "vgSepRatioSDXL",
             "vgBenignMaxSD": "vgBenignMaxSDOneFive", "vgBenignMaxXL": "vgBenignMaxSDXL",
             "vgSubMinSD": "vgSwapMinSDOneFive", "vgSubMinXL": "vgSwapMinSDXL",
             "vgMatrixAccBf": "vgAccBfSixteenMinSDOneFive", "vgFalseSlashCount": "vgCertFailures",
             "vgSameMachineMax": "vgSelfNoiseMax", "vgImgExceed": "vgVaeExceedRate",
             "vgGuideAccept": "vgSteerAccBNinety", "vgGuidePSNR": "vgSteerPsnrBNinety",
             "vgGuideFlip": "vgSteerFlipBNinety", "vgGuideFlipRand": "vgRandFlipBNinety"}
    for new, old in alias.items():
        if old in v:
            p[new] = v[old]
    a = R.get("gate", {}).get("analyze", {})
    if a.get("available"):
        ms = a.get("models", {})
        ratios = [num(ms[mk].get("ratio")) for mk in ("sd15", "sdxl") if ms.get(mk, {}).get("ratio") is not None]
        if ratios:
            p["vgSepRatioMin"] = fx(min(ratios))
        words = [f"{'holds' if ms[mk]['per_step_ok'] else 'fails'} for {MODEL_NAME[mk]}" for mk in ("sd15", "sdxl")
                 if ms.get(mk, {}).get("per_step_ok") is not None]
        if words:
            p["vgPerStepRule"] = "; ".join(words)
    low = lowest_psnr(R)
    if low:
        p["vgPSNRMinMedian"] = fx(low[0], 1)
        p["vgPSNRMinSetting"] = f"{MODEL_NAME[low[1]]}, {esc(low[2])}"
    e2 = R.get("e2", {}).get("sd15", {})
    if e2.get("available") and e2.get("has_tau"):
        fp = [r["acceptance"]["rate"] for r in e2["pairs"] if not r["involves_bf16"] and r["acceptance"].get("rate") is not None]
        if fp:
            p["vgMatrixAccFp"] = pct(min(fp))
        bf = e2.get("bf16", {})
        if bf.get("evaluable"):
            p["vgBfVerdict"] = "supported" if bf.get("supported") else "not supported"
        rates = [r["rate"] for r in e2["split"]["pairwise"] if r["rate"] is not None]
        if rates:
            p["vgSplitRateMax"] = pct(max(rates))
        det = [r["step_rate"] for r in e2.get("cheats", []) if r["step_rate"] is not None]
        if det:
            p["vgCheatDetectMin"] = pct(min(det))
    e4 = R.get("e4", {})
    for arm in e4.get("arms", []) if e4.get("available") else []:
        if arm["mode"] == "steer" and arm["budget"] == 0.9 and arm["lpips"].get("n"):
            p["vgGuideLPIPS"] = fx(arm["lpips"]["point"], 3)
    b = R.get("bond", {})
    if b.get("available"):
        p["vgFeasibleCells"] = f"{b['n_feasible']} of {b['n_cells']}"
        cell = next((c for c in b["grid"] if all(abs(c[k] - val) < 1e-12 for k, val in PAPER_REF_CELL.items())), None)
        if cell:
            p["vgMinBond"] = (fx(cell["B_min"]) + r"\,\ensuremath{C_{\mathrm{job}}}" if cell["feasible"]
                              else REASON_TEXT.get(cell["reason"], "infeasible"))
    c = R.get("committee", {})
    if c.get("available"):
        r = next((x for x in c["rows"] if (x["composition"], x["m"], x["rule"]) == ("worst", 5, "three_state")), None)
        if r:
            h = r["honest"]
            p["vgCommitteeFS"] = pct(h["job_false_slash"]["4"]["point"], 1)
            if "job_grey" in h:
                p["vgGreyRate"] = pct(h["job_grey"]["4"]["point"], 1)
            p["vgExpRecomp"] = fx(4 * (5 + num(h["grey_rate"]["point"])), 1)
            if r["cheats"]:
                p["vgCommitteeMiss"] = pct(max(num(x["job_miss"]["4"]["point"]) for x in r["cheats"].values()), 1)
    e5 = R.get("e5", {})
    if e5.get("available"):
        sd = {r["job"]: r for r in e5["paths"].get("sd15", [])}
        xl = {r["job"]: r for r in e5["paths"].get("sdxl", [])}
        for job, mac in (("normal", "vgGasUnaudited"), ("challenged_k4", "vgGasAudited"), ("grey", "vgGasAppeal")):
            if job in sd:
                p[mac] = gas(sd[job]["gas_total"])
        if "challenged_k4" in sd:
            p["vgBlobsSD"] = str(sd["challenged_k4"]["blobs_total"])
        if "challenged_k4" in xl:
            p["vgBlobsXL"] = str(xl["challenged_k4"]["blobs_total"])
        for N, mac, key in ((1000, "vgCostPerImage", "eth_per_image"), (1, "vgCostPerImageSingle", "eth_per_image"),
                            (1000, "vgCostPerImageAttest", "eth_per_image_with_attestation")):
            r = _amort(e5, "sd15", N, 0.05, REF_PRICE)
            if r and r.get(key) is not None:
                p[mac] = sci(r[key]) + r"\,ETH"
    e8 = R.get("e8", {})
    if e8.get("available"):
        words = [rf"{esc(j['label'])} $\to$ {esc(str(j['outcome']).lower().replace('_', ' '))}" for j in e8["jobs"]]
        p["vgDemoOutcome"] = ", ".join(words) + ("" if e8.get("all_as_expected") is not False
                                                 else " (not all as expected)")
    return p


def render_numbers(values: dict, fixture: bool, real=()) -> str:
    """real: macro names whose values come from real measurements even in fixture mode (E5); never marked."""
    lines = ["% Generated by analysis/make_tables.py -- do not edit by hand. Macro list: analysis/SCHEMAS.md.",
             f"% Data status: {'FIXTURE (synthetic data, NOT experimental results)' if fixture else 'RESULTS'}",
             r"\providecommand{\vgFixtureMark}[1]{#1\textsuperscript{\,[FIXTURE]}}" if fixture else
             r"\providecommand{\vgFixtureMark}[1]{#1}"]
    if fixture and real:
        lines.insert(2, "% Except: " + ", ".join(sorted(real)) + " -- from W1's results/chain/costs.json and "
                        "results/e2e/e2e_results.json (real CPU runs on a local chain), not fixture data.")
    for name, desc in MACRO_DOCS.items():
        val = values.get(name, "n/a")
        if fixture and name != "vgDataStatus" and name not in real:
            val = r"\vgFixtureMark{" + val + "}"
        lines.append(rf"\newcommand{{\{name}}}{{{val}}}% {desc}")
    return "\n".join(lines) + "\n"


def write_all(R: dict, out_dir: str) -> list[str]:
    fixture = bool(R.get("meta", {}).get("fixture"))
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for fn in TABLES:
        for name, text in fn(R, fixture):
            with open(os.path.join(out_dir, name), "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            written.append(name)
    with open(os.path.join(out_dir, "numbers.tex"), "w", encoding="utf-8", newline="\n") as f:
        e5 = R.get("e5", {})
        real = set(E5_MACROS) if e5.get("available") and not e5.get("fixture") else set()
        if R.get("e8", {}).get("available"):
            real |= set(E8_MACROS)
        f.write(render_numbers(build_macros(R), fixture, real))
    written.append("numbers.tex")
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="analysis_results.json written by analysis/run_all.py")
    ap.add_argument("--out", default=os.path.join("paper", "generated"))
    a = ap.parse_args()
    with open(a.data, encoding="utf-8") as f:
        R = json.load(f)
    for name in write_all(R, a.out):
        print(os.path.join(a.out, name))


if __name__ == "__main__":
    main()

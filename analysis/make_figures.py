"""PDF figures for the paper from analysis_results.json (written by analysis/run_all.py).

Standalone on purpose: it needs only numpy + matplotlib and is run by a separate interpreter
(the project venv has no matplotlib), in isolated mode so nothing is written into that environment:

    <python-with-matplotlib> -I -B analysis/make_figures.py --data paper/generated/data/analysis_results.json \
        --out paper/figs/generated

Figures are LNCS-sized (full width 12.0 cm), 7 pt fonts, TrueType-embedded, colour-blind-safe palette
(validated categorical slots blue / orange / aqua on white; single-hue blue ramp for magnitudes).
Fixture data gets a diagonal "FIXTURE" watermark on every figure.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm, Normalize  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

CM = 1 / 2.54
FULL_W = 12.0 * CM  # LNCS text width is 12.2 cm
MAX_W_CM = 12.2
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # validated categorical slots 1-3 (light, white surface)
PURPLE, EMPTY = "#8b5ab5", "#eeeeee"
INK, INK2, MUTED, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#898781", "#e6e6e3", "#f0efec"
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]  # blue 100..700
CMAP = LinearSegmentedColormap.from_list("vg_blue", RAMP)
MODEL_NAME = {"sd15": "SD1.5", "sdxl": "SDXL"}
CONFIGS = ["A_fp16", "A_bf16", "A_fp32", "B_fp16", "B_bf16", "B_fp32"]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "lines.linewidth": 1.2, "lines.markersize": 3.5, "figure.dpi": 150, "savefig.dpi": 300,
})


def num(x):
    if x is None:
        return math.nan
    if isinstance(x, str):
        try:
            return float(x)
        except ValueError:
            return math.nan
    return float(x)


def arr(xs):
    return np.array([num(x) for x in xs], dtype=float)


def pdf_size_cm(path: str) -> tuple[float, float]:
    """Page size of a single-page matplotlib PDF, read from its /MediaBox (points -> cm)."""
    import re

    with open(path, "rb") as f:
        m = re.search(rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]", f.read())
    x0, y0, x1, y1 = (float(v) for v in m.groups())
    return (x1 - x0) / 72 * 2.54, (y1 - y0) / 72 * 2.54


class Out:
    def __init__(self, out_dir: str, fixture: bool):
        self.dir, self.fixture, self.written, self.skipped = out_dir, fixture, [], []
        os.makedirs(out_dir, exist_ok=True)

    def save(self, fig, name: str, *, fixed_size=False):
        if self.fixture:  # watermark sized to the figure so it never widens the tight bounding box
            wm = 15.0 * min(1.0, fig.get_size_inches()[0] / FULL_W)
            fig.text(0.5, 0.5, "FIXTURE - synthetic data, not results", ha="center", va="center", rotation=22,
                     fontsize=wm, fontweight="bold", color=MUTED, alpha=0.35, zorder=1000)
        path = os.path.join(self.dir, name)
        meta = {"Title": ("FIXTURE (synthetic) " if self.fixture else "") + name, "Creator": "analysis/make_figures.py"}
        # Paper panels have explicit physical margins: tight cropping would change
        # their printed scale (and hence every font size) at inclusion time.
        fig.savefig(path, bbox_inches=None if fixed_size else "tight", pad_inches=0.02, metadata=meta)
        for _ in range(4):  # guard: the tight bounding box must stay within the LNCS text width
            w = pdf_size_cm(path)[0]
            if w <= MAX_W_CM:
                break
            fw, fh = fig.get_size_inches()
            fig.set_size_inches(fw * (MAX_W_CM - 0.15) / w, fh)
            fig.savefig(path, bbox_inches="tight", pad_inches=0.02, metadata=meta)
        plt.close(fig)
        self.written.append(f"{name} ({pdf_size_cm(path)[0]:.1f} x {pdf_size_cm(path)[1]:.1f} cm)")

    def skip(self, name: str, why: str):
        self.skipped.append(f"{name}: {why}")


# ----------------------------------------------------------------------------------------------
def fig_single_vs_rerun(R, out: Out):
    name = "fig_single_vs_rerun.pdf"
    e3 = R.get("e3", {})
    prof = (e3.get("profiles") or {}).get("test_cross") or {}
    pairs = e3.get("pairs") or {}
    fig, ax = plt.subplots(figsize=(FULL_W, 5.4 * CM))
    if e3.get("available") and prof.get("n"):
        s = np.arange(1, len(prof["median"]) + 1)
        med, mx = arr(prof["median"]), arr(prof["max"])
        ax.fill_between(s, med, mx, color=BLUE, alpha=0.18, linewidth=0)
        ax.plot(s, med, color=BLUE, label="single step $r_s$, A$\\leftrightarrow$B (median; band: max)")
        selfp = (e3.get("profiles") or {}).get("calib_self") or {}
        if selfp.get("n"):
            ax.plot(s, arr(selfp["median"]), color=AQUA, ls="--", marker="o", ms=2.2,
                    label="same-machine re-run (median)")
        ax.plot(s, arr(e3["tau"]), color=INK, ls=":", lw=1.0, label="tolerance $\\tau_s$")
        if pairs.get("n"):
            pm, px = arr(pairs["median"])[1:], arr(pairs["max"])[1:]
            ss = np.arange(1, len(pm) + 1)
            ax.fill_between(ss, pm, px, color=ORANGE, alpha=0.18, linewidth=0)
            ax.plot(ss, pm, color=ORANGE, marker="s", ms=2.2,
                    label="full rerun $\\|x_s^A-x_s^B\\|/\\|x_s^A\\|$ (median; band: max)")
        src = "E3 test set, SD1.5 R*"
    else:
        g = (R.get("gate", {}).get("figures", {}).get("sd15") or {})
        rows = {r["setting"]: r for r in g.get("settings", [])}
        r = rows.get("B9")
        if not r:
            out.skip(name, "no E3 profiles and no GATE B9 units")
            plt.close(fig)
            return
        s = np.arange(1, len(r["per_step_median"]) + 1)
        ax.fill_between(s, arr(r["per_step_median"]), arr(r["per_step_max"]), color=BLUE, alpha=0.18, linewidth=0)
        ax.plot(s, arr(r["per_step_median"]), color=BLUE, label="single-step $r_s$ (GATE B9: GPU B), median / max")
        if r.get("full_rel_latent_median") is not None:
            ax.plot([s[-1]], [num(r["full_rel_latent_median"])], marker="s", color=ORANGE, ls="none", ms=5,
                    label="full rerun, final latent rel. error (median)")
        src = "GATE B9 fallback (no E3 trajectory pairs)"
    ax.set_yscale("log")
    ax.set_xlabel("denoising step $s$")
    ax.set_ylabel("relative error")
    ax.set_xlim(0.5, s[-1] + 0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, handlelength=2.2, columnspacing=1.2)
    ax.set_title(f"Single-step recomputation vs. full rerun ({src})", loc="left", color=INK)
    out.save(fig, name)


def fig_separation(R, out: Out):
    """Tier-relative SD1.5 residuals and the uncalibrated SDXL gate boundary."""
    name = "fig_gate_residuals.pdf"
    figs = R.get("gate", {}).get("figures", {})
    e3 = R.get("e3", {})
    if not all((figs.get(m) or {}).get("separation", {}).get("available") for m in ("sd15", "sdxl")):
        out.skip(name, "both GATE models are needed for the tier-boundary panels")
        return
    if not e3.get("available") or e3.get("model") != "sd15" or not e3.get("tau"):
        out.skip(name, "SD1.5 E3 tolerance and honest cross-GPU profiles are required")
        return
    tau = arr(e3["tau"])
    benign_settings = [f"B{i}" for i in range(1, 11) if i != 4]
    fig, axes = plt.subplots(1, 2, figsize=(12.0 * CM, 4.18 * CM))
    axes[0].set_position([0.92 / 12, 1.44 / 4.18, 4.68 / 12, 2.29 / 4.18])
    axes[1].set_position([7.05 / 12, 1.44 / 4.18, 4.79 / 12, 2.29 / 4.18])
    for ax, mk in zip(axes, ("sd15", "sdxl")):
        gate = figs[mk]
        rows = {row["setting"]: row for row in gate["settings"]}
        other_max = np.max([arr(rows[key]["per_step_max"]) for key in benign_settings], axis=0)
        swap_min = arr(gate["separation"]["swap_min"])
        s = np.arange(1, len(swap_min) + 1)
        if mk == "sd15":
            ax.plot(s, arr(e3["profiles"]["test_cross"]["max"]) / tau,
                    color=BLUE, lw=1.05, marker="o", ms=2.8, mfc="white", mew=0.8,
                    markevery=(0, 6), zorder=4, label="honest cross-GPU, max")
            other_max, swap_min = other_max / tau, swap_min / tau
            bf16 = arr(rows["B4"]["per_step_median"]) / tau
        else:
            bf16 = arr(rows["B4"]["per_step_max"])
        # Staggered markers distinguish coincident curves without moving any data.
        ax.plot(s, other_max, color=AQUA, ls=(0, (4, 2)), lw=1.1,
                marker="D", ms=2.3, markevery=(3, 6), zorder=5, label="non-bf16 benign, max")
        ax.plot(s, bf16, color=PURPLE, ls=(0, (2, 1)), lw=1.2,
                label="bf16: SD1.5 median / SDXL max")
        ax.plot(s, swap_min, color=ORANGE, lw=1.2, label="model swap (S), min")
        ax.set_yscale("log")
        if mk == "sd15":
            ax.axhline(1, color=INK2, ls="--", lw=0.65)
            ax.axhline(2, color=INK2, ls="--", lw=0.65)
            lo, hi = ax.get_ylim()
            ax.axhspan(lo, 1, color=AQUA, alpha=0.08, lw=0, zorder=0)
            ax.axhspan(1, 2, color=EMPTY, lw=0, zorder=0)
            ax.axhspan(2, hi, color=ORANGE, alpha=0.08, lw=0, zorder=0)
            ax.set_ylim(lo, hi)
            # The early-step grey region has more clearance than its right edge.
            for x, y, label in ((0.97, 0.75, r"pass ($\leq 1$)"), (0.30, 1.30, "grey (1-2)"),
                                (0.80, 3.0, r"fail ($\geq 2$)")):
                ax.text(x, y, label, transform=ax.get_yaxis_transform(),
                        fontsize=6.5, color=INK, ha="right", va="center")
            ax.set_ylabel(r"residual $r_s/\tau_s$", labelpad=2)
            ax.set_title("SD1.5: declared fp16 tier", loc="left", color=INK, pad=4)
        else:
            ax.plot(s, 10 * arr(gate["separation"]["benign_max"]), color=INK2, ls="--", lw=0.8)
            ax.text(0.04, 0.88, r"gate bar: $10\times$ pooled max", transform=ax.transAxes,
                    fontsize=6.5, color=INK, va="top")
            ax.set_ylabel(r"residual $r_s$", labelpad=2)
            ax.set_title("SDXL: no calibrated tier", loc="left", color=INK, pad=4)
        if mk == "sd15":
            ax.set_yticks([0.3, 1, 2, 6], [r"$0.3$", r"$1$", r"$2$", r"$6$"])
        ax.tick_params(axis="y", which="minor", labelleft=False)
        ax.set_xlabel("denoising step $s$", labelpad=1.5)
        ax.set_xlim(0.5, s[-1] + 0.5)
        ax.set_xticks([5, 10, 15, 20, 25, 30])
        ax.tick_params(pad=2, length=2.5)
        ax.grid(axis="x", visible=False)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=2,
               handlelength=2.5, handletextpad=0.6, columnspacing=2.2, labelspacing=0.3, borderaxespad=0)
    out.save(fig, name, fixed_size=True)


def _heat(ax, M, labels_x, labels_y, norm, annot, title, fs=5.5):
    im = ax.imshow(M, cmap=CMAP, norm=norm, aspect="equal")
    ax.set_xticks(range(len(labels_x)), [c.replace("_", "-") for c in labels_x], rotation=45, ha="right")
    ax.set_yticks(range(len(labels_y)), [c.replace("_", "-") for c in labels_y])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(labels_x)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels_y)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isfinite(M[i, j]):
                continue
            dark = norm(M[i, j]) > 0.55
            ax.text(j, i, annot[i][j], ha="center", va="center", fontsize=fs, color="white" if dark else INK)
    ax.set_xlabel("verifier configuration")
    ax.set_title(title, loc="left", color=INK)
    return im


def fig_matrix(R, out: Out, name="fig_acceptance_matrix.pdf", models=("sd15", "sdxl"), size=(FULL_W, 6.4 * CM),
               paper_layout=False):
    e2 = R.get("e2", {})
    panels = [m for m in models if (e2.get(m) or {}).get("available")]
    if not panels:
        out.skip(name, "no E2 data")
        return
    fig, axes = plt.subplots(1, len(panels), figsize=size, squeeze=False)
    binary = False
    for ax, mk in zip(axes[0], panels):
        e = e2[mk]
        rows = {(r["producer"], r["verifier"]): r for r in e["pairs"]}
        P = [c for c in CONFIGS if any(k[0] == c for k in rows)]
        V = [c for c in CONFIGS if any(k[1] == c for k in rows)]
        M = np.full((len(P), len(V)), np.nan)
        annot = [["" for _ in V] for _ in P]
        if e.get("has_tau"):
            denominators = {(r.get("acceptance") or {})["n_eval"] for r in rows.values()
                            if (r.get("acceptance") or {}).get("n_eval")}
            counts_only = paper_layout and len(denominators) == 1
            for i, p in enumerate(P):
                for j, v in enumerate(V):
                    r = rows.get((p, v))
                    if r and (r.get("acceptance") or {}).get("n_eval"):
                        a = r["acceptance"]
                        M[i, j] = a["accepted"] / a["n_eval"]
                        annot[i][j] = str(a['accepted']) if counts_only else f"{a['accepted']}/{a['n_eval']}"
            title = (f"{MODEL_NAME[mk]}: honest jobs accepted\nunder $\\tau_s$ (of {next(iter(denominators))})"
                     if counts_only else f"{MODEL_NAME[mk]}: job acceptance under $\\tau_s$")
            binary = counts_only and np.all(np.isin(M[np.isfinite(M)], [0, 1]))
            if binary:
                # Keep the count labels; colour is only a redundant binary key.
                ax.imshow(M, cmap=ListedColormap([EMPTY, BLUE]), vmin=0, vmax=1, aspect="auto")
                ax.grid(False)
                ax.set_xticks(range(len(V)), [v.replace("_", "\n") for v in V])
                ax.set_yticks(range(len(P)), [p.replace("_", " ") for p in P])
                ax.set_xticks(np.arange(-0.5, len(V), 1), minor=True)
                ax.set_yticks(np.arange(-0.5, len(P), 1), minor=True)
                ax.grid(which="minor", color="white", linewidth=0.6)
                ax.tick_params(which="both", length=0, pad=3)
                for i, p in enumerate(P):
                    for j, v in enumerate(V):
                        ax.text(j, i, annot[i][j], ha="center", va="center", fontsize=6.5, color=INK)
                for configs, line in ((P, ax.axhline), (V, ax.axvline)):
                    for i in range(1, len(configs)):
                        if configs[i].split("_")[0] != configs[i - 1].split("_")[0]:
                            line(i - 0.5, color=INK, lw=0.8)
                for sp in ax.spines.values():
                    sp.set_visible(False)
                n = next(iter(denominators))
                fig.legend(handles=[Patch(facecolor=EMPTY, label=f"0/{n}"),
                                    Patch(facecolor=BLUE, label=f"{n}/{n}")],
                           loc="upper right", bbox_to_anchor=(0.98, 0.98), ncol=2,
                           handlelength=1.0, handletextpad=0.4, columnspacing=1.0, borderaxespad=0)
                fig.text(0.07, 0.955, "Accepted jobs", fontsize=7, va="top", color=INK)
                continue
            im = _heat(ax, M, V, P, Normalize(0, 1), annot, title, fs=6.5 if paper_layout else 5.5)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.set_label("accepted share", color=INK2)
        else:
            for i, p in enumerate(P):
                for j, v in enumerate(V):
                    r = rows.get((p, v))
                    if r:
                        M[i, j] = num(r["raw"]["p99"])
                        annot[i][j] = f"{M[i, j]:.0e}".replace("e-0", "e-")
            pos = M[np.isfinite(M) & (M > 0)]
            norm = LogNorm(pos.min(), pos.max()) if pos.size else Normalize(0, 1)
            im = _heat(ax, np.where(M > 0, M, np.nan), V, P, norm, annot,
                       f"{MODEL_NAME[mk]}: p99 of $r_s$ (no $\\tau$ table)", fs=6.0 if paper_layout else 5.5)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.set_label("p99 rel_eps", color=INK2)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=6)
    axes[0][0].set_ylabel("producer configuration")
    if binary:
        ax = axes[0][0]
        ax.set_position([1.42 / 5.4, 0.94 / 4.4, 3.65 / 5.4, 2.96 / 4.4])
        ax.set_xlabel("verifier", labelpad=3)
        ax.set_ylabel("producer", labelpad=3)
    elif paper_layout:
        ax = axes[0][0]
        ax.set_position([1.12 / 5.4, 1.20 / 4.40, 3.48 / 5.4, 2.42 / 4.40])
        ax.set_aspect("auto")
        ax.grid(which="minor", color="white", linewidth=0.6)
        ax.tick_params(pad=1.5, length=2)
        ax.set_xlabel("verifier configuration", labelpad=2)
        ax.set_ylabel("producer configuration", fontsize=6.5, labelpad=1.5)
        ax.set_title(ax.get_title(loc="left"), loc="left", pad=5)
        cb.ax.set_position([4.70 / 5.4, 1.20 / 4.40, 0.12 / 5.4, 2.42 / 4.40])
        if e.get("has_tau"):
            cb.set_ticks([0, 0.5, 1])
        cb.ax.tick_params(labelsize=6.5, pad=1.5, length=2)
        cb_label = cb.ax.get_ylabel()
        cb.set_label("")
        fig.text(4.90 / 5.4, 0.63 / 4.40, cb_label.replace(" ", "\n"),
                 fontsize=6.5, ha="center", va="center")
    else:
        fig.tight_layout(w_pad=1.0)
    out.save(fig, name, fixed_size=paper_layout)


MARK = {"p_le_f": r"$\times$", "empty_interval": r"$\emptyset$", "honest_loss_budget": "L", "missing_input": "?"}


def bond_label(v: float, compact: bool) -> str:
    """Display-only rounding: compact bonds >=10 are integers, smaller ones use two significant digits."""
    if compact:
        if v == 0:
            return "0"
        if v >= 10:
            return f"{v:.0f}"
        # Keep the leading zero, and the decimal place in labels such as 1.0.
        rounded = float(f"{v:.2g}")
        label = np.format_float_positional(rounded, trim="-")
        return label + ".0" if 1 <= rounded < 10 and rounded.is_integer() else label
    if v == 0:
        return "0"
    if v < 0.01:
        return "<0.01"
    if v < 1:
        return f"{v:.2g}"
    if v < 10:
        return f"{v:.1f}"
    if v < 1000:
        return f"{v:.0f}"
    return f"{v / 1000:.0f}k"


def fig_bond(R, out: Out, name="fig_bond_region.pdf", size=(FULL_W, 8.6 * CM), fs=6.0, compact=False):
    b = R.get("bond", {})
    if not b.get("available"):
        out.skip(name, f"bond analysis not available ({b.get('reason')})")
        return
    ks, qs = [1, 2, 4, 8], [0.01, 0.05, 0.1, 0.2, 1.0]
    combos = [(0.0, 0.01), (0.0, 0.1), (1.0, 0.01), (1.0, 0.1)]
    idx = {(c["k"], c["q"], c["P"], c["L_H"]): c for c in b["grid"]}
    vals = [num(c["B_min"]) for c in b["grid"] if c["feasible"]]
    vmax = max([v for v in vals if np.isfinite(v)] + [1.0])
    norm = Normalize(0, math.log10(1 + vmax))
    fig, axes = plt.subplots(2, 2, figsize=size, sharex=True, sharey=True)
    for ax, (P, LH) in zip(axes.ravel(), combos):
        ax.grid(False)
        for i, k in enumerate(ks):
            for j, q in enumerate(qs):
                c = idx.get((k, q, P, LH))
                if c is None:
                    continue
                if c["feasible"]:
                    v = num(c["B_min"])
                    col = CMAP(norm(math.log10(1 + v)))
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=col, edgecolor="white",
                                               lw=0.5 if compact else 1.2))
                    lab = bond_label(v, compact)
                    ax.text(j, i, lab, ha="center", va="center", fontsize=fs,
                            color="white" if norm(math.log10(1 + v)) > 0.55 else INK)
                else:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                               facecolor=EMPTY if compact else NEUTRAL, edgecolor="white",
                                               lw=0.5 if compact else 1.2, hatch=None if compact else "////"))
                    if not compact or c["reason"] != "empty_interval":
                        ax.text(j, i, MARK.get(c["reason"], "?"), ha="center", va="center",
                                fontsize=fs if compact else fs + 1, color=INK)
        if compact:
            # A single label replaces repeated empty-set glyphs in wholly empty columns.
            empty_cols = [j for j, q in enumerate(qs)
                          if all((idx.get((k, q, P, LH)) or {}).get("reason") == "empty_interval" for k in ks)]
            if len(empty_cols) > 1 and empty_cols == list(range(empty_cols[0], empty_cols[-1] + 1)):
                ax.text(np.mean(empty_cols), 1.5, "no feasible\nbond", ha="center", va="center",
                        fontsize=6.5, color=INK, linespacing=1.1,
                        bbox=dict(facecolor=EMPTY, edgecolor="none", pad=1.5))
        ax.set_xlim(-0.5, len(qs) - 0.5)
        ax.set_ylim(-0.5, len(ks) - 0.5)
        ax.set_xticks(range(len(qs)), [f"{q:g}" for q in qs])
        ax.set_yticks(range(len(ks)), [str(k) for k in ks])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"$P = {P:g}$, $L_H = {LH:g}$", loc="left", color=INK, pad=2 if compact else 6)
    for ax in axes[1]:
        ax.set_xlabel("$q$" if compact else "audit rate $q$")
    for ax in axes[:, 0]:
        ax.set_ylabel("$k$" if compact else "steps per audit $k$")
    if compact:
        for i, ax in enumerate(axes.ravel()):
            x = 0.60 if i % 2 == 0 else 3.76
            y = 2.58 if i < 2 else 1.17
            ax.set_position([x / 6.6, y / 4.0, 2.70 / 6.6, 1.08 / 4.0])
            ax.tick_params(axis="both", which="both", length=1.5, pad=1.5)
            # Shared upper-row ticks are hidden, leaving a clear title gutter.
            ax.tick_params(axis="x", bottom=i >= 2, labelbottom=i >= 2)
            ax.set_xlabel("$q$" if i >= 2 else "", labelpad=0)
            if i % 2 == 0:
                ax.set_ylabel("$k$", labelpad=1)
        note = (r"Min. $B/C_{\mathrm{job}}$; grey: infeasible; L: loss budget" "\n"
                f"$f_U$ = {100 * num(b['f_U']):.2f}% (Bonferroni)")
        if any(not c["feasible"] and c["reason"] == "p_le_f"
               for (k, q, P, LH), c in idx.items() if k in ks and q in qs and (P, LH) in combos):
            note += r"; $\times$: $p_{a,L}\leq f_U$"
        fig.text(0.02, 0.015, note, fontsize=6.5, color=INK, ha="left", va="bottom", linespacing=1.1)
    else:
        fig.tight_layout(h_pad=0.6, w_pad=0.6)
        note = (f"numbers: smallest feasible bond $B$ (units of $C_{{\\mathrm{{job}}}}$); "
                f"$S_U/(q\\,p_L - q\\,f_U) - P \\leq B \\leq L_H/(q\\,f_U) - P$; "
                f"$f_U$ = {100 * num(b['f_U']):.2f}% (at $\\alpha/K$)\n"
                f"$\\times$ some saving strategy has $p_{{a,L}} \\leq f_U$;   $\\emptyset$ empty interval;   "
                f"L $L_H/(q\\,f_U) - P < 0$;   ? missing input")
        fig.text(0.01, 0.0, note, fontsize=fs, color=INK2, ha="left", va="top")
    out.save(fig, name, fixed_size=compact)


# Fixed-size panels are included at native scale in the two paper minipages.
HALF_RC = {"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5}


def fig_precision_matrix(R, out: Out):
    """Half-width SD1.5 acceptance matrix for the paper's minipage (Fig. matrix a)."""
    with plt.rc_context(HALF_RC):
        fig_matrix(R, out, name="fig_precision_matrix.pdf", models=("sd15",),
                   size=(5.4 * CM, 4.40 * CM), paper_layout=True)


def fig_feasibility_map(R, out: Out):
    """Half-width feasible-bond map for the paper's minipage (Fig. matrix b)."""
    with plt.rc_context(HALF_RC):
        fig_bond(R, out, name="fig_feasibility_map.pdf", size=(6.6 * CM, 4.0 * CM), fs=6.5, compact=True)


def fig_committee(R, out: Out):
    name = "fig_committee.pdf"
    c = R.get("committee", {})
    if not c.get("available"):
        out.skip(name, f"committee simulation not available ({c.get('reason')})")
        return
    T = str(c["T"])
    rows = {(r["composition"], r["m"], r["rule"]): r for r in c["rows"]}
    ms = sorted({r["m"] for r in c["rows"]})
    cheats = sorted({a for r in c["rows"] for a in r["cheats"]})
    hard = None
    if cheats:  # cheat with the highest single-verifier miss rate: the most informative panel
        hard = max(cheats, key=lambda a: num(rows[("uniform", 1, "median")]["cheats"][a]["step_miss"]["point"]))
    npan = 3 if hard else 2
    fig, axes = plt.subplots(1, npan, figsize=(FULL_W, 4.8 * CM))
    styles = {"uniform": dict(ls="-", marker="o"), "worst": dict(ls="--", marker="s")}
    colors = {"median": BLUE, "three_state": ORANGE}

    def series(ax, getter, rules=("median", "three_state")):
        for comp in ("uniform", "worst"):
            for rule in rules:
                pts = [(m, getter(rows[(comp, m, rule)])) for m in ms if (comp, m, rule) in rows]
                if not pts:
                    continue
                x = np.array([p[0] for p in pts], dtype=float)
                y = np.array([100 * num(p[1]["point"]) for p in pts])
                lo = np.array([100 * num(p[1].get("lo")) for p in pts])
                hi = np.array([100 * num(p[1].get("hi")) for p in pts])
                off = (-0.08 if rule == "median" else 0.08) + (0.0 if comp == "uniform" else 0.16)
                ax.errorbar(x + off, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)], color=colors[rule],
                            capsize=1.5, elinewidth=0.6, label=f"{rule.replace('_', '-')}, {comp}", **styles[comp])
        ax.set_xticks(ms)
        ax.set_xlabel("committee size $m$")

    series(axes[0], lambda r: r["honest"]["job_false_slash"][T])
    axes[0].set_ylabel("percent")
    axes[0].set_title("(a) honest job false slash\n(full audit)", loc="left", color=INK)
    series(axes[1], lambda r: r["honest"]["grey_rate"], rules=("three_state",))
    axes[1].set_title("(b) grey-zone rate\n(honest steps, three-state)", loc="left", color=INK)
    if hard:
        series(axes[2], lambda r: r["cheats"][hard]["step_miss"])
        axes[2].set_title(f"(c) step miss rate\n({hard})", loc="left", color=INK)
    h, lab = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.0)
    fig.legend(h, lab, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    out.save(fig, name)


def _thumb(path, max_px=256):
    img = plt.imread(path)
    if img.dtype != np.uint8 and img.max() <= 1.0:
        img = (img * 255).astype(np.uint8)
    f = int(math.ceil(max(img.shape[:2]) / max_px))
    if f > 1:
        h, w = (img.shape[0] // f) * f, (img.shape[1] // f) * f
        img = img[:h, :w].reshape(h // f, f, w // f, f, -1).mean(axis=(1, 3)).astype(np.uint8)
    return img[..., :3]


def fig_steer_examples(R, out: Out):
    name = "fig_steer_examples.pdf"
    ex = (R.get("e4") or {}).get("examples") or []
    ex = [e for e in ex if e.get("honest") and os.path.exists(e["honest"])]
    if not ex:
        out.skip(name, "no E4 example images")
        return
    cols = ["honest"] + sorted([k for k in ex[0] if k.startswith("steer_")], key=lambda k: float(k.split("_")[1])) + \
        [k for k in ex[0] if k.startswith("random_")]
    titles = {"honest": "honest"}
    for k in cols[1:]:
        mode, b = k.split("_")
        titles[k] = f"{'steered' if mode == 'steer' else 'random dir.'}, $b={b}$"
    fig, axes = plt.subplots(len(ex), len(cols), figsize=(FULL_W, FULL_W / len(cols) * len(ex) * 1.08), squeeze=False)
    for i, e in enumerate(ex):
        for j, k in enumerate(cols):
            ax = axes[i][j]
            ax.axis("off")
            if e.get(k) and os.path.exists(e[k]):
                ax.imshow(_thumb(e[k]))
            if i == 0:
                ax.set_title(titles[k], fontsize=6.5, color=INK)
        axes[i][0].text(-0.06, 0.5, f"job {e['job']}\n$\\to$ {e.get('target_job')}", transform=axes[i][0].transAxes,
                        ha="right", va="center", fontsize=6, color=INK2)
    fig.tight_layout(pad=0.2, w_pad=0.2, h_pad=0.3)
    out.save(fig, name)


def fig_steer_summary(R, out: Out):
    name = "fig_steer_summary.pdf"
    e4 = R.get("e4") or {}
    if not e4.get("available"):
        out.skip(name, "no E4 data")
        return
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 4.6 * CM))
    for mode, col, mk in (("steer", ORANGE, "s"), ("random", BLUE, "o")):
        arms = sorted([a for a in e4["arms"] if a["mode"] == mode], key=lambda a: a["budget"])
        if not arms:
            continue
        b = np.array([a["budget"] for a in arms])
        y = np.array([num(a["d_margin"]["point"]) for a in arms])
        lo, hi = np.array([num(a["d_margin"]["lo"]) for a in arms]), np.array([num(a["d_margin"]["hi"]) for a in arms])
        axes[0].errorbar(b, y, yerr=[y - lo, hi - y], color=col, marker=mk, capsize=1.5, elinewidth=0.6,
                         label="greedy steering" if mode == "steer" else "random direction, same norm")
        fr = [((a["flip"].get("rate_eligible") or {}).get("rate")) for a in arms]
        axes[1].plot(b, [100 * num(f) for f in fr], color=col, marker=mk)
    axes[0].axhline(0, color=MUTED, lw=0.6)
    axes[0].set_xlabel("budget $b$ (fraction of $\\tau_s$)")
    axes[0].set_ylabel("CLIP margin change")
    axes[0].set_title("(a) CLIP margin change (tgt $-$ src)\n(median, 95% CI over jobs)", loc="left", color=INK)
    axes[1].set_xlabel("budget $b$ (fraction of $\\tau_s$)")
    axes[1].set_ylabel("percent of eligible jobs")
    axes[1].set_title("(b) preference flips\n(eligible jobs)", loc="left", color=INK)
    for ax in axes:
        ax.set_xticks(sorted({a["budget"] for a in e4["arms"]}))
    h, lab = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.2)
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    out.save(fig, name)


FIGURES = (fig_single_vs_rerun, fig_separation, fig_matrix, fig_precision_matrix, fig_bond, fig_feasibility_map,
           fig_committee, fig_steer_examples,
           fig_steer_summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.data, encoding="utf-8") as f:
        R = json.load(f)
    out = Out(a.out, bool(R.get("meta", {}).get("fixture")))
    for fn in FIGURES:
        fn(R, out)
    print(f"figures written to {a.out}: {', '.join(out.written) or 'none'}")
    for s in out.skipped:
        print(f"figure skipped: {s}")


if __name__ == "__main__":
    main()

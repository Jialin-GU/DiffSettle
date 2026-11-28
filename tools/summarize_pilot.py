"""Summarise a CPU pilot run (exp/cpu_pilot.py) into <run>/SUMMARY.md. Pure CSV processing.

usage: python tools/summarize_pilot.py results/pilot/run1
"""
import csv
import glob
import json
import os
import sys

import numpy as np


def read(run, prefix):
    rows = []
    for fn in sorted(glob.glob(os.path.join(run, f"{prefix}_*.csv"))):
        with open(fn, encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    return rows


def fmt(x):
    return "—" if x is None else f"{x:.2e}"


def main(run):
    cfg = json.load(open(os.path.join(run, "config.json"), encoding="utf-8"))
    steps = read(run, "steps")
    for r in steps:
        r["rel_eps"] = float(r["rel_eps"])
        r["step"] = int(r["step"])
    full, vae, steer = read(run, "full"), read(run, "vae"), read(run, "steer")
    T = cfg["steps"]
    out = [f"# CPU 试点汇总（不是关卡结果）", "",
           f"- 设置：SD1.5，{cfg['res']}×{cfg['res']}，Euler ancestral {T} 步，CFG {cfg['guidance']}，"
           f"{len(cfg['prompts'])} 个自拟提示词，参考配置 = CPU fp32 / SDPA / CFG 合批 / 8 线程",
           "- 单步误差 rel_eps = ‖eps_重算 − eps_承诺反解‖ / ‖eps_重算‖（vgen/engine.py::check_step）", ""]

    groups = {}
    for r in steps:
        groups.setdefault((r["kind"], r["setting"]), []).append(r)
    out += ["## 1. 单步误差（所有提示词 × 所有步）", "",
            "| 类型 | 设置 | 提示词数 | 最小 | 中位数 | 最大 |", "|---|---|---|---|---|---|"]
    order = sorted(groups, key=lambda k: (k[0] != "benign", np.median([r["rel_eps"] for r in groups[k]])))
    for k in order:
        v = np.array([r["rel_eps"] for r in groups[k]])
        if k == ("cheat", "skip_even"):  # only skipped steps deviate
            v = np.array([r["rel_eps"] for r in groups[k] if r["step"] % 2 == 0])
        out.append(f"| {'良性' if k[0] == 'benign' else '作弊'} | {k[1]}{'（只统计被跳的偶数步）' if k[1] == 'skip_even' else ''} | "
                   f"{len({r['prompt'] for r in groups[k]})} | {fmt(v.min())} | {fmt(float(np.median(v)))} | {fmt(v.max())} |")
    out.append("")

    def bmax(names):
        v = [r["rel_eps"] for r in steps if r["kind"] == "benign" and r["setting"] in names]
        return max(v) if v else None

    fp32_benign = [s for (k, s) in groups if k == "benign" and s not in ("same_settings", "bf16", "fp16")]
    cheats = sorted({s for (k, s) in groups if k == "cheat"})
    out += ["## 2. 分离比（作弊最小值 ÷ 良性最大值）", "",
            "| 作弊 | 作弊最小值 | ÷ fp32 良性最大 | ÷ 含 fp16 | ÷ 含 bf16 |", "|---|---|---|---|---|"]
    b32, b16, bb = bmax(fp32_benign), bmax(fp32_benign + ["fp16"]), bmax(fp32_benign + ["fp16", "bf16"])
    for c in cheats:
        v = [r["rel_eps"] for r in groups[("cheat", c)] if c != "skip_even" or r["step"] % 2 == 0]
        m = min(v)
        out.append(f"| {c} | {fmt(m)} | {m / b32:.1f} | {m / b16 if b16 else float('nan'):.1f} | "
                   f"{m / bb if bb else float('nan'):.1f} |")
    out += ["", f"良性最大值：fp32 各设置 {fmt(b32)}；加 fp16 {fmt(b16)}；加 bf16 {fmt(bb)}。", ""]

    out += ["## 3. 逐步看（每一步：良性最大 vs 各作弊最小）", "",
            "| 步 | fp32 良性最大 | fp16 最大 | bf16 最大 | int8 最小 | lora_0.001 最小 | lora_0.01 最小 | controlnet 最小 | prompt_swap 最小 |",
            "|---|---|---|---|---|---|---|---|---|"]
    for s in range(1, T + 1):
        def agg(kind, names, fn):
            v = [r["rel_eps"] for r in steps if r["kind"] == kind and r["setting"] in names and r["step"] == s]
            return fn(v) if v else None
        out.append(f"| {s} | {fmt(agg('benign', fp32_benign, max))} | {fmt(agg('benign', ['fp16'], max))} | "
                   f"{fmt(agg('benign', ['bf16'], max))} | {fmt(agg('cheat', ['int8'], min))} | "
                   f"{fmt(agg('cheat', ['lora_0.001'], min))} | {fmt(agg('cheat', ['lora_0.01'], min))} | "
                   f"{fmt(agg('cheat', ['controlnet_1.0'], min))} | {fmt(agg('cheat', ['prompt_swap'], min))} |")
    out.append("")

    if full:
        out += ["## 4. 整图（从同一种子完整重跑或作弊生成，与参考图比）", "",
                "| 类型 | 设置 | PSNR 中位数（dB） | 最大像素差中位数 | 8×8 块误差最大值中位数 | 最终潜变量相对误差中位数 |",
                "|---|---|---|---|---|---|"]
        fg = {}
        for r in full:
            fg.setdefault((r["kind"], r["setting"]), []).append(r)
        for k in sorted(fg, key=lambda k: (k[0] != "benign", -np.median([float(r["psnr"]) for r in fg[k]]))):
            rs = fg[k]
            med = lambda key: float(np.median([float(r[key]) for r in rs]))
            out.append(f"| {'良性' if k[0] == 'benign' else '作弊'} | {k[1]} | {med('psnr'):.1f} | {med('max_abs'):.0f} | "
                       f"{med('local_max'):.1f} | {med('rel_final_latent'):.2e} |")
        out.append("")
    if vae:
        out += ["## 5. VAE 解码检查（与参考图比，单位：0–255 灰度级）", "",
                "| 情形 | 最大像素差（中位数） | 8×8 块平均误差的最大值（中位数） | PSNR 中位数 |", "|---|---|---|---|"]
        vg = {}
        for r in vae:
            vg.setdefault(r["case"], []).append(r)
        for c, rs in vg.items():
            med = lambda key: float(np.median([float(r[key]) for r in rs]))
            out.append(f"| {c} | {med('max_abs'):.0f} | {med('local_max'):.1f} | {med('psnr'):.1f} |")
        out.append("")
    if steer:
        out += ["## 6. 容差内引导（每步偏离恰好等于 τ，朝另一张图的潜变量推）", "",
                "| 提示词 | τ | 每步实测最大 rel_eps | 与诚实结果 PSNR | 与目标图 PSNR（诚实结果与目标图本来的 PSNR） | 潜变量离目标（诚实时） |",
                "|---|---|---|---|---|---|"]
        for r in steer:
            out.append(f"| {r['prompt']} | {float(r['tau']):g} | {float(r['max_step_rel_eps']):.2e} | "
                       f"{float(r['psnr_vs_honest']):.1f} | {float(r['psnr_vs_target']):.1f}（{float(r['psnr_honest_vs_target']):.1f}） | "
                       f"{float(r['latent_dist_to_target']):.3f}（{float(r['latent_dist_honest_to_target']):.3f}） |")
        out.append("")
    with open(os.path.join(run, "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])

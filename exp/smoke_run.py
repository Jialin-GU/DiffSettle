"""E0 smoke test and schedule calibration (PROJECT_OVERVIEW section 7; sprint plan 3.1).

On one machine, run 2 prompts through every setting that machine uses in the gate (E1) and in E2-E4, and record
seconds per CFG step, peak GPU memory, OOM / NaN flags, model-load and VAE-decode times; then project the hours of the
machine's whole queue from the call counts of every stage (gate_plan here, plan() in cert/matrix/steer_run).

    machine A: python exp/smoke_run.py --machine A --root /root/autodl-fs/vgen/results
    machine B: python exp/smoke_run.py --machine B --root /root/autodl-fs/vgen/results
    CPU rehearsal (local SD1.5, 128 px, T=4; SDXL = tiny stand-in): add --dry

Outputs <root>/smoke/<machine>/timing.json (written after every item) and SMOKE_<machine>.md, plus env.json.
Smoke numbers only calibrate the schedule; they never enter a result. Prompts are 3 built-in sentences, not
PartiPrompts, so no experiment sample is touched.
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import os
import statistics
import sys
import time
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from exp import common as C  # noqa: E402  (sets CUDA_VISIBLE_DEVICES="" when --dry is given)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from exp import gate_run as G  # noqa: E402
from vgen import engine as E  # noqa: E402
from vgen import models as Mo  # noqa: E402

SMOKE_SCHEMA = "vgen-w2-smoke-v1"
SMOKE_PROMPTS = ["a red fox sitting in fresh snow, golden hour photograph",
                 "a bowl of ramen with a soft-boiled egg, studio lighting",
                 "an isometric illustration of a tiny lighthouse on a rocky island"]
PLACEHOLDER_TAU = 0.01  # E4 steering timing only; the real tau table does not exist at smoke time
DECODE_RESIDENT = ("B5", "B6", "fp32")  # items followed by a decode with their fp32 copy still resident


@dataclasses.dataclass(frozen=True)
class Item:
    name: str
    weights: str  # base | copy | swap0 | swap1 | synlora | int8 | lcm | distilled
    settings: E.ComputeSettings
    sampler: str = "euler_a"
    mod: str | None = None  # verify | skip_even | prompt_swap | cfg_half | steer
    models: tuple = ("sd15", "sdxl")
    note: str = ""


def items_for(machine: str) -> list[Item]:
    REF, BA = G.REF, G.BENIGN_A
    if machine == "A":
        return [Item("R", "base", REF, note="R* = gate R = E2 A-fp16; E3; E4 honest"),
                Item("R_ddim", "base", REF, "ddim", note="gate DDIM side analysis"),
                Item("verify", "base", REF, mod="verify", note="single-step check under R*"),
                *[Item(n, "base", BA[n]) for n in ("B1", "B2", "B3", "B7", "B8")],
                Item("skip_even", "base", REF, mod="skip_even"),
                Item("prompt_swap", "base", REF, mod="prompt_swap"),
                Item("cfg_half", "base", REF, mod="cfg_half"),
                Item("steer", "base", REF, mod="steer", models=("sd15",), note="E4 steering, 2 CFG calls/step"),
                Item("B4", "copy", BA["B4"], note="= E2 A-bf16"),
                Item("B5", "copy", BA["B5"], note="= E2 A-fp32"),
                Item("B6", "copy", BA["B6"]),
                Item("S1", "swap0", REF), Item("S2", "swap1", REF),
                Item("synlora", "synlora", REF, note="random LoRA rel 0.1"),
                Item("int8", "int8", REF), Item("lcm", "lcm", REF, note="LCM-LoRA weight 1.0"),
                Item("distilled", "distilled", REF)]
    return [Item("R", "base", REF, note="gate B9 = E2 B-fp16; E3; E4 verify"),
            Item("R_ddim", "base", REF, "ddim", note="gate B9 DDIM"),
            Item("verify", "base", REF, mod="verify", note="single-step check under R*"),
            Item("bf16", "copy", C.settings_for_dtype("bf16"), note="E2 B-bf16"),
            Item("fp32", "copy", C.settings_for_dtype("fp32"), note="gate B10 = E2 B-fp32")]


# ----------------------------------------------------------------------------------------------
# Call-count plan of the gate (mirrors the loops of gate_run.Runner.run_A / run_B; T=30, 50 prompts)
# ----------------------------------------------------------------------------------------------
def gate_plan(machine: str, n: int = G.N_PROMPTS, T: int = 30) -> list[dict]:
    out = []
    for key in ("sd15", "sdxl"):
        traj = n * T  # CFG calls for one setting x all prompts (generate or check)
        if machine == "A":
            calls = {"R": 0, "R_ddim": traj}
            calls["R"] += traj  # reference euler_a (ddim reference counted in R_ddim)
            for b in ("B1", "B2", "B3", "B7", "B8"):
                calls[b] = 2 * traj  # 30 checks + 30-step regeneration per prompt
            calls["skip_even"] = n * (T // 2 + T % 2)
            calls["R"] += traj + 2 * traj + 2 * traj  # skip_even verify, prompt_swap gen+verify, cfg_half gen+verify
            calls["B4"] = 4 * traj  # euler_a + ddim
            calls["B5"] = calls["B6"] = 2 * traj
            calls["S1"] = calls["S2"] = 2 * traj  # euler_a + ddim generations
            calls["R"] += 2 * 2 * traj  # swap verifications with base (2 swaps x 2 samplers)
            calls["synlora"] = len(G.SYN_LORA) * traj
            calls["int8"] = traj
            calls["lcm"] = len(G.LCM_WEIGHTS) * traj
            calls["distilled"] = traj
            calls["R"] += (len(G.SYN_LORA) + 1 + len(G.LCM_WEIGHTS) + 1) * traj  # verifications with base
            decodes = n * (2 + 5 + 3 + 2 + 2 + 4 + len(G.SYN_LORA) + 1 + len(G.LCM_WEIGHTS) + 1)
            loads = 1 + 3 + 2 + len(G.SYN_LORA) + 1 + len(G.LCM_WEIGHTS) + 1
            out.append({"stage": f"gate_{key}", "model": key, "calls": calls, "decodes": decodes,
                        "decode_kind": "gate", "lowprec_decodes": 2 * n, "loads": loads})
        else:
            out.append({"stage": f"gate_{key}", "model": key,
                        "calls": {"R": 2 * traj, "R_ddim": 2 * traj, "fp32": 2 * traj},
                        "decodes": 3 * n, "decode_kind": "gate", "lowprec_decodes": 0, "loads": 2})
    return out


def all_plans(machine: str) -> list[dict]:
    from exp import cert_run, matrix_run, steer_run

    return gate_plan(machine) + cert_run.plan(machine) + matrix_run.plan(machine) + steer_run.plan(machine)


ALIASES = {"A": {"fp16": "R", "bf16": "B4", "fp32": "B5"}, "B": {"fp16": "R", "bf16": "bf16", "fp32": "fp32"}}


def project(machine: str, items: list[dict], decode: dict, gate_vae_device: str) -> dict:
    """Hours per stage = sum(calls x s/CFG-step) + decodes x decode time + loads x load time (no safety margin)."""
    t = {}
    for it in items:
        if it["status"] in ("ok", "nan") and it.get("s_per_cfg_median") is not None:
            t.setdefault(it["model"], {})[it["item"]] = it["s_per_cfg_median"]
    loads = {}
    for it in items:
        if it.get("load_s") is not None:
            loads.setdefault(it["model"], []).append(it["load_s"])
    stages, totals, incomplete = [], {"cpu": 0.0, "cuda": 0.0}, []
    for st in all_plans(machine):
        key, tm = st["model"], t.get(st["model"], {})
        unet_s, fallback = 0.0, []
        for item, n in st["calls"].items():
            name = ALIASES[machine].get(item, item)
            if name not in tm:
                fallback.append(item)
                name = "R"
            unet_s += n * tm.get(name, math.nan)
        dec = decode.get(key, {})
        load_s = st["loads"] * (statistics.median(loads[key]) if loads.get(key) else math.nan)
        low_s = st.get("lowprec_decodes", 0) * (dec.get("device_fp32_s") or 0.0)
        row = {"stage": st["stage"], "model": key, "calls": st["calls"], "unet_h": unet_s / 3600,
               "load_h": load_s / 3600, "fallback_items": fallback, "extra_h": st.get("extra_h", 0.0)}
        for vd in ("cpu", "cuda"):
            d = dec.get("cpu_fp32_s") if (st["decode_kind"] == "gate" and vd == "cpu") else dec.get("device_fp32_s")
            row[f"decode_h_{vd}"] = st["decodes"] * (d if d is not None else math.nan) / 3600
            row[f"hours_{vd}"] = row["unet_h"] + row["load_h"] + row[f"decode_h_{vd}"] + low_s / 3600 + row["extra_h"]
            if math.isfinite(row[f"hours_{vd}"]):
                totals[vd] += row[f"hours_{vd}"]
            elif st["stage"] not in incomplete:
                incomplete.append(st["stage"])
        stages.append(row)
    return {"gate_vae_device_configured": gate_vae_device, "stages": stages,
            "total_hours_gate_decode_cpu": totals["cpu"], "total_hours_gate_decode_cuda": totals["cuda"],
            "total_hours": totals.get(gate_vae_device, totals["cpu"]), "incomplete_stages": incomplete,
            "note": "pure compute projection from smoke timings; no safety margin, no waiting for the other machine; "
                    "stages listed in incomplete_stages lack a timing and are left out of the totals"}


# ----------------------------------------------------------------------------------------------
class Smoke(C.Experiment):
    name = "smoke"

    def __init__(self, root: str, machine: str, mode: str, steps: int | None, n_prompts: int, models, only=None):
        super().__init__(root, machine, mode, phase="smoke", need_prompts=False)
        self.out = os.path.join(self.dir, machine)
        os.makedirs(self.out, exist_ok=True)
        self.steps, self.n_prompts, self.model_keys, self.only = steps, n_prompts, models, only
        self.resident = machine == "A" and mode == "real"  # gate run_A keeps the fp16 base UNet resident
        self.rows: list[dict] = []
        self.decode_rows: dict = {}
        self.trajs: dict = {}

    def models(self, key: str) -> C.ModelSet:
        if key not in self._models:
            self._models[key] = C.ModelSet(key, self.mode, steps=self.steps if self.mode == "real" else None)
        return self._models[key]

    # -- building the UNet of an item (same construction order as gate_run: configure, then transform) ------------
    def build(self, key: str, it: Item):
        ms, rt = self.models(key), self.rt(key, it.settings)
        label = None
        if it.weights in ("base", "copy", "synlora", "int8"):
            u = ms.unet()
        elif it.weights.startswith("swap"):
            k = int(it.weights[4:])
            if ms.mode == "real":
                repo, rev, variant = ms.m["swaps"][k]
                u = ms.hub.unet(repo=repo, rev=rev, variant=variant)
            else:
                u, label = ms.unet(), f"stand-in: random_lora_(0.1, seed={100 + k}) as in the gate dry run"
        elif it.weights == "lcm":
            if ms.mode == "real":
                u = ms.hub.lcm_unet(1.0)
            else:
                u, label = ms.unet(), "stand-in: random_lora_(0.05, seed=500) (LCM-LoRA not available locally)"
        elif it.weights == "distilled":
            if ms.mode == "real":
                repo, rev, variant = ms.m["distilled"]
                u = ms.hub.unet(repo=repo, rev=rev, variant=variant)
            else:
                u, label = ms.unet(), "stand-in: base UNet (distilled model not available locally)"
        else:
            raise ValueError(it.weights)
        u = E.configure_unet(u, rt)
        if it.weights == "synlora":
            Mo.random_lora_(u, 0.1, rank=8, seed=1234)
        elif it.weights == "int8":
            Mo.fake_int8_(u)
        elif it.weights.startswith("swap") and ms.mode != "real":
            Mo.random_lora_(u, 0.1, seed=100 + int(it.weights[4:]))
        elif it.weights == "lcm" and ms.mode != "real":
            Mo.random_lora_(u, 0.05, rank=8, seed=500)
        return u, label

    # -- one item ---------------------------------------------------------------------------------
    def run_item(self, key: str, it: Item, base, base_load_s=None):
        ms = self.models(key)
        sched = E.make_schedule(it.sampler, ms.T, eta=1.0 if it.sampler == "euler_a" else 0.0)
        row = {"model": key, "item": it.name, "note": it.note, "settings": it.settings.as_dict(),
               "runtime": self.rt(key, it.settings).as_dict(), "sampler": it.sampler, "mod": it.mod,
               "status": "ok", "nan": False, "error": None, "stand_in": None, "load_s": None,
               "cfg_calls": 0, "first_call_s": None, "s_per_cfg_median": None, "s_per_cfg_mean": None,
               "peak_alloc_gb": None, "peak_reserved_gb": None}
        cuda = self.device == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        times: list[float] = []

        def timed(d):
            def f(x, t, c_in):
                t0 = time.perf_counter()
                e = d(x, t, c_in)  # GuidedDenoiser ends with a device->host copy, so this is synchronised
                times.append(time.perf_counter() - t0)
                if not np.isfinite(e).all():
                    row["nan"] = True
                return e
            return f

        unet = None
        try:
            if it.weights == "base":
                unet = base
                row["load_s"] = base_load_s
                E.configure_unet(unet, self.rt(key, it.settings))  # attention backend of B1/B2/B3 (as the gate)
            else:
                unet = self._load(key, it, row)
            prompts = SMOKE_PROMPTS[:self.n_prompts]
            st = None
            for i, p in enumerate(prompts):
                seed = C.job_seed(p)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    st = self._run_mod(key, it, unet, sched, p, seed, timed)
                if st is not None:
                    if not all(np.isfinite(s).all() for s in st):
                        row["nan"] = True
                    if it.name == "R":
                        self.trajs[(key, i)] = st
            if it.name in DECODE_RESIDENT and st is not None:
                row["decode_resident"] = self.decode_resident(key, st[-1], row)
        except Exception as ex:  # noqa: BLE001 - every failure is recorded, the smoke test goes on
            row["status"] = "oom" if C.is_oom(ex) else "error"
            row["error"] = f"{type(ex).__name__}: {str(ex)[:500]}"
        finally:
            if unet is not None and unet is not base:
                del unet
            if base is not None:
                E.configure_unet(base, self.rt(key, G.REF))
            C.free_memory()
        if row["status"] == "ok" and row["nan"]:
            row["status"] = "nan"
        row["cfg_calls"] = len(times)
        if times:
            row["first_call_s"] = times[0]
            rest = times[1:] or times
            row["s_per_cfg_median"] = statistics.median(rest)
            row["s_per_cfg_mean"] = statistics.fmean(rest)
        if cuda:  # the larger of the item's own peak and anything measured after decode_resident reset the counters
            row["peak_alloc_gb"] = max(row["peak_alloc_gb"] or 0.0, torch.cuda.max_memory_allocated() / 2**30)
            row["peak_reserved_gb"] = max(row["peak_reserved_gb"] or 0.0, torch.cuda.max_memory_reserved() / 2**30)
        return row

    def _load(self, key, it, row):
        t0 = time.time()
        if self.mode == "dry":
            C.wait_for_memory(8.0, self.log)
        u, label = self.build(key, it)
        row["load_s"] = time.time() - t0
        row["stand_in"] = label or (self.models(key).label if self.models(key).stand_in else None)
        return u

    def _run_mod(self, key, it, unet, sched, p, seed, timed):
        ms = self.models(key)
        cs = it.settings
        if it.mod == "verify":
            st = self.trajs.get((key, SMOKE_PROMPTS.index(p)))
            if st is None:
                raise RuntimeError("no R trajectory to verify (R item failed)")
            d = timed(self.den(key, unet, cs, p))
            for s in range(1, ms.T + 1):
                E.check_step(d, sched, seed, s, st[s - 1], st[s])
            return None
        if it.mod == "skip_even":
            d = timed(self.den(key, unet, cs, p))
            cache = {}

            def eps_fn(s, x):  # the gate's skip-even cheat
                if s % 2 == 0 and "eps" in cache:
                    return cache["eps"]
                co = sched.coef(s)
                cache["eps"] = d(x, co.t, co.c_in)
                return cache["eps"]
            return E.generate(d, sched, seed, ms.shape, eps_fn=eps_fn)
        if it.mod == "prompt_swap":
            return E.generate(timed(self.den(key, unet, cs, SMOKE_PROMPTS[2])), sched, seed, ms.shape)
        if it.mod == "cfg_half":
            return E.generate(timed(self.den(key, unet, cs, p, guidance=ms.cfg / 2)), sched, seed, ms.shape)
        if it.mod == "steer":
            from exp.steer_run import steering_eps_fn

            dh, dt = timed(self.den(key, unet, cs, p)), timed(self.den(key, unet, cs, SMOKE_PROMPTS[2]))
            fn = steering_eps_fn(dh, dt, sched, [PLACEHOLDER_TAU] * ms.T, 0.9, "steer", 0, ms.shape, [])
            return E.generate(dh, sched, seed, ms.shape, eps_fn=fn)
        return E.generate(timed(self.den(key, unet, cs, p)), sched, seed, ms.shape)

    def decode_resident(self, key: str, latent, row: dict) -> dict:
        """One fp32 VAE decode on this device while the item's fp32 UNet copy (and, on A, the fp16 base) is resident:
        the gate's B5/B6 (A) and B10 (B) decode exactly like this when VGEN_GATE_VAE_DEVICE=cuda."""
        out = {"resident": "fp16 base + this fp32 copy" if self.resident else "this fp32 copy", "status": "ok"}
        cuda = self.device == "cuda"
        if cuda:  # keep the item's own peak, then measure the decode alone
            row["peak_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
            row["peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 2**30
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        try:
            self.decode(key, latent)
        except Exception as ex:  # noqa: BLE001
            if not C.is_oom(ex):
                raise
            out.update(status="oom", error=f"{type(ex).__name__}: {str(ex)[:300]}")
        out["secs"] = time.perf_counter() - t0
        if cuda:
            out["peak_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
            out["peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 2**30
            out["total_gb"] = torch.cuda.get_device_properties(0).total_memory / 2**30
        self.log.info("decode_resident", f"{key}/{row['item']}", **{k: v for k, v in out.items() if k != "error"})
        return out

    # -- VAE decode timings: device fp32 (runners; gate if approved), CPU fp32 (gate default), fp16/bf16 NaN flags --
    def measure_decode(self, key: str) -> dict:
        ms, out = self.models(key), {}
        st = self.trajs.get((key, 0))
        if st is None:
            return {"error": "no R trajectory"}
        lat = st[-1]
        try:
            vae = self.vae(key)
            ts = []
            for _ in range(2):
                t0 = time.perf_counter()
                img = self.decode(key, lat)
                ts.append(time.perf_counter() - t0)
            out.update(device=self.device, device_fp32_first_s=ts[0], device_fp32_s=ts[1])
            if self.device == "cuda":
                import copy

                out["device_peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 2**30
                cpu_vae = copy.deepcopy(vae).to("cpu")
                threads = torch.get_num_threads()
                torch.set_num_threads(G.REF.threads)  # the gate's CPU decode runs with the REF thread count
                t0 = time.perf_counter()
                cimg = Mo.decode(cpu_vae, lat, ms.scale)
                out["cpu_fp32_s"] = time.perf_counter() - t0
                torch.set_num_threads(threads)
                out["cpu_vs_device_max_abs"] = float(np.abs(cimg.astype(int) - img.astype(int)).max())
                del cpu_vae
                for name, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
                    low = copy.deepcopy(vae)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        z = torch.from_numpy((lat / ms.scale).astype(np.float32)).to(self.device, dt)
                        with torch.no_grad():
                            x = low.to(dt).decode(z).sample.float()
                    out[f"{name}_decode_nan"] = bool(not torch.isfinite(x).all())
                    del low, x
            else:
                out["cpu_fp32_s"] = ts[1]
        except Exception as ex:  # noqa: BLE001
            out["error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
            out["oom"] = C.is_oom(ex)
        C.free_memory()
        return out

    # -- program ------------------------------------------------------------------------------------
    def run(self) -> dict:
        self.log.info("start", mode=self.mode, gpu=self.gpu, steps=self.steps, prompts=self.n_prompts)
        C.write_json(os.path.join(self.out, "env.json"), C.capture_env(self.device, {"mode": self.mode}), indent=1)
        start = {}
        if self.device == "cuda":
            free, total = torch.cuda.mem_get_info()
            start = {"gpu_free_gb": free / 2**30, "gpu_total_gb": total / 2**30}
        t_all = time.time()
        for key in self.model_keys:
            self.ensure_cond(key, SMOKE_PROMPTS)
            items = [it for it in items_for(self.machine) if key in it.models and (not self.only or it.name in self.only)]
            base, base_load_s = None, None
            for it in items:
                if it.weights == "base" and base is None:
                    t0 = time.time()
                    try:
                        base = self.load_unet(key, G.REF)
                    except Exception as ex:  # noqa: BLE001
                        self.rows.append({"model": key, "item": it.name, "status": "oom" if C.is_oom(ex) else "error",
                                          "error": f"base load: {type(ex).__name__}: {str(ex)[:300]}", "note": it.note,
                                          "nan": False, "stand_in": None, "load_s": None, "cfg_calls": 0,
                                          "first_call_s": None, "s_per_cfg_median": None, "s_per_cfg_mean": None,
                                          "peak_alloc_gb": None, "peak_reserved_gb": None})
                        continue
                    base_load_s = time.time() - t0
                if it.weights != "base" and base is not None and not self.resident:
                    base = None  # one UNet at a time unless the gate keeps the base resident (machine A)
                    C.free_memory()
                row = self.run_item(key, it, base, base_load_s if it.weights == "base" else None)
                if it.weights == "base":
                    base_load_s = None  # attribute the base load to the first base item only
                self.rows.append(row)
                self.log.info("item", f"{key}/{it.name}", status=row["status"], s_per_cfg=row["s_per_cfg_median"],
                              peak_gb=row["peak_reserved_gb"], load_s=row["load_s"], error=row["error"])
                if it.name == "R":
                    self.decode_rows[key] = self.measure_decode(key)
                    self.log.info("decode", key, **{k: v for k, v in self.decode_rows[key].items()
                                                     if isinstance(v, (int, float, bool, str))})
                self.save(start, time.time() - t_all, final=False)
            del base
            self._vae.pop(key, None)
            C.free_memory()
        return self.save(start, time.time() - t_all, final=True)

    def save(self, start: dict, wall: float, final: bool) -> dict:
        gate_vae = os.environ.get("VGEN_GATE_VAE_DEVICE", "cpu")
        proj = project(self.machine, self.rows, self.decode_rows, gate_vae) if final else None
        doc = {"schema": SMOKE_SCHEMA, "machine": self.machine, "mode": self.mode, "gpu": self.gpu, "final": final,
               "created": C.now_iso(), "wall_s": wall, "params": {"prompts": SMOKE_PROMPTS[:self.n_prompts],
               "steps": {k: self.models(k).T for k in self.model_keys}, "resident_base": self.resident,
               "placeholder_tau": PLACEHOLDER_TAU}, "gpu_memory_at_start": start, "items": self.rows,
               "decode": self.decode_rows, "projection": proj, "code_sha256": self.code["combined"]}
        C.write_json(os.path.join(self.out, "timing.json"), doc, indent=1)
        if final:
            with open(os.path.join(self.out, f"SMOKE_{self.machine}.md"), "w", encoding="utf-8") as f:
                f.write(summary_md(doc))
            self.log.info("done", wall_s=wall, total_h=proj["total_hours"])
        return doc


def _f(v, spec=".3g"):
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, spec)


def summary_md(doc: dict) -> str:
    m = doc["machine"]
    L = [f"# E0 冒烟测速：{m} 机（自动生成，只用于排程）", "",
         f"- GPU：{doc['gpu']}；模式：{doc['mode']}；总耗时 {doc['wall_s'] / 60:.1f} 分钟",
         f"- 提示词：{len(doc['params']['prompts'])} 条内置句子（不是 PartiPrompts）；步数：{doc['params']['steps']}",
         f"- 开始时显存：{doc['gpu_memory_at_start'] or '—'}", ""]
    if doc["mode"] != "real":
        L += ["> **CPU 演练**：数字只说明流程能跑通，不能用来排程。", ""]
    bad = [r for r in doc["items"] if r["status"] != "ok"]
    bad_dec = [r for r in doc["items"] if (r.get("decode_resident") or {}).get("status", "ok") != "ok"]
    L += ["## 需要注意", ""]
    L += ([f"- **{r['model']}/{r['item']}：{r['status']}** {r['error'] or ''}" for r in bad]
          + [f"- **{r['model']}/{r['item']}：fp32 副本常驻时的 GPU 解码 OOM** {r['decode_resident'].get('error', '')}"
             for r in bad_dec]) or ["- 没有 OOM、NaN 或报错。"]
    dec = [r for r in doc["items"] if r.get("decode_resident")]
    if dec:
        L += ["", "## fp32 UNet 副本常驻时的 fp32 VAE 解码（关卡 B5、B6、B10 用 GPU 解码时的最坏情形）", "",
              "| 模型 | 设置 | 常驻 | 状态 | 秒 | 解码时峰值显存 GB（reserved） | 显存总量 GB |", "|---|---|---|---|---|---|---|"]
        for r in dec:
            d = r["decode_resident"]
            L.append(f"| {r['model']} | {r['item']} | {d['resident']} | {d['status']} | {_f(d.get('secs'), '.2f')} | "
                     f"{_f(d.get('peak_reserved_gb'), '.1f')} | {_f(d.get('total_gb'), '.1f')} |")
    L += ["", "## 各设置", "", "| 模型 | 设置 | 状态 | 秒/CFG 步（中位数） | 首次调用（秒） | 峰值显存 GB（reserved） | 加载（秒） | 备注 |",
          "|---|---|---|---|---|---|---|---|"]
    for r in doc["items"]:
        L.append(f"| {r['model']} | {r['item']} | {r['status']} | {_f(r['s_per_cfg_median'], '.4f')} | "
                 f"{_f(r['first_call_s'], '.3f')} | {_f(r['peak_reserved_gb'], '.1f')} | {_f(r['load_s'], '.1f')} | "
                 f"{r['note']}{'；' + r['stand_in'] if r['stand_in'] else ''} |")
    L += ["", "## VAE 解码（fp32）", "", "| 模型 | 本机设备解码（秒） | CPU 解码（秒，关卡默认） | fp16 解码 NaN | bf16 解码 NaN |",
          "|---|---|---|---|---|"]
    for k, d in doc["decode"].items():
        L.append(f"| {k} | {_f(d.get('device_fp32_s'), '.3f')} | {_f(d.get('cpu_fp32_s'), '.2f')} | "
                 f"{d.get('fp16_decode_nan', '—')} | {d.get('bf16_decode_nan', '—')} |")
    p = doc["projection"]
    if p:
        L += ["", "## 整个队列的预计时长（推算，未加余量，不含等待另一台机器）", "",
              "| 阶段 | 模型 | UNet（h） | 加载（h） | 解码（h，关卡 CPU 解码） | 合计（h，关卡 CPU 解码） | 合计（h，关卡 GPU 解码） | 用 R 代替的设置 |",
              "|---|---|---|---|---|---|---|---|"]
        for s in p["stages"]:
            L.append(f"| {s['stage']} | {s['model']} | {_f(s['unet_h'], '.2f')} | {_f(s['load_h'], '.2f')} | "
                     f"{_f(s['decode_h_cpu'], '.2f')} | {_f(s['hours_cpu'], '.2f')} | {_f(s['hours_cuda'], '.2f')} | "
                     f"{', '.join(s['fallback_items']) or '—'} |")
        L += ["", f"- **合计（关卡 CPU 解码，即现行默认）：{_f(p['total_hours_gate_decode_cpu'], '.1f')} h**",
              f"- 合计（若批准关卡改用 GPU 解码）：{_f(p['total_hours_gate_decode_cuda'], '.1f')} h",
              f"- 当前配置 VGEN_GATE_VAE_DEVICE = {p['gate_vae_device_configured']}", ""]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machine", choices=["A", "B"], required=True)
    ap.add_argument("--root", required=True, help="results root on the share, e.g. /root/autodl-fs/vgen/results")
    ap.add_argument("--models", default="sd15,sdxl")
    ap.add_argument("--prompts", type=int, default=2, choices=[1, 2])
    ap.add_argument("--steps", type=int, default=None, help="real runs: shorten trajectories (default: T=30)")
    ap.add_argument("--items", default=None, help="comma-separated subset of item names")
    ap.add_argument("--dry", action="store_true", help="CPU rehearsal with local SD1.5 (and a tiny SDXL stand-in)")
    a = ap.parse_args(argv)
    models = tuple(m for m in a.models.split(",") if m)
    only = set(a.items.split(",")) if a.items else None
    return C.run_cli(lambda: Smoke(a.root, a.machine, "dry" if a.dry else "real", a.steps, a.prompts, models,
                                   only).run())


if __name__ == "__main__":
    sys.exit(main())

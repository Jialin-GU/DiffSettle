"""E2 precision acceptance matrix and E2b cheat trajectories (docs/PREREG_ADDENDUM.md section 2).

Phases:
    produce     this machine's 3 generation configs ({fp16, bf16, fp32 TF32 off} on this machine, rest as R*) for
                SD1.5 ranks 441-460 and SDXL ranks 441-450
    verify      every available trajectory of BOTH machines (6 producer configs), all steps, under this machine's 3
                verifier configs (the diagonal included)
    e2b-regen   machine A only. The gate runner does not save cheat trajectories, so this phase re-generates exactly the
                4 named SD1.5 cheats -- S1 swap (dreamshaper-8), LCM-LoRA 0.5, int8, skip-even -- for the first 20 gate
                prompts through the gate runner's own code (gate_run.Runner: REF settings, gate seeds, gate weight
                transforms) and checks every decoded image against the image_sha256 of the matching gate unit
    e2b-verify  the 80 cheat trajectories, all steps, under this machine's 3 verifier configs
    summary     per (model, producer, verifier) rel_eps statistics; SD1.5 ratios to tau_s and acceptance when the E3
                table is frozen; E2b per-step detection (runner summary; W4 owns the analysis)
    status      coverage

    python exp/matrix_run.py <phase> --machine A --root /root/autodl-fs/vgen/results [--models sd15,sdxl] [--dry]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from exp import common as C  # noqa: E402  (sets CUDA_VISIBLE_DEVICES="" when --dry is given)

import numpy as np  # noqa: E402

from exp import gate_run as G  # noqa: E402
from vgen import engine as E  # noqa: E402
from vgen import models as Mo  # noqa: E402
from vgen.spec import image_digest  # noqa: E402

VERIFY_SCHEMA = "vgen-w2-e2-verify-v1"
E2B_VERIFY_SCHEMA = "vgen-w2-e2b-verify-v1"
SUMMARY_SCHEMA = "vgen-w2-e2-summary-v1"
RANGE = {"sd15": "e2_sd15", "sdxl": "e2_sdxl"}
E2B_N = 20  # first 20 gate prompts
E2B_MATCH_RELDIFF = 1e-4  # PREREG 2: relative difference above which a regenerated trajectory is a deviation
# (short name, gate unit group, gate setting name) -- names exactly as gate_run.Runner.run_A writes them
E2B_CHEATS = [("S1", "swap", "S1:" + G.MODELS["sd15"]["swaps"][0][0]), ("lcm_lora_0.5", "other", "lcm_lora_0.5"),
              ("int8", "other", "int8"), ("skip_even", "other", "skip_even")]


def gate_skip_even(sched):
    """The gate's skip-even cheat (copied from gate_run.Runner.run_A: even steps reuse the previous eps)."""
    cache = {}

    def lazy(d):
        def eps_fn(s, x):
            if s % 2 == 0 and "eps" in cache:
                return cache["eps"]
            co = sched.coef(s)
            cache["eps"] = d(x, co.t, co.c_in)
            return cache["eps"]
        cache.clear()
        return eps_fn
    return lazy


class Matrix(C.Experiment):
    name = "e2"

    def jobs(self, key: str) -> list[tuple[int, str]]:
        return C.select_ranks(self.ranked, RANGE[key], self.limit)

    def traj_dir(self, key: str, pcfg: str, rank: int) -> str:
        return os.path.join(self.dir, "traj", key, pcfg, f"r{rank:04d}")

    def fail_path(self, key: str, pcfg: str, rank: int) -> str:
        return os.path.join(self.dir, "traj", key, pcfg, f"r{rank:04d}.failed.json")

    def unit_path(self, key: str, vcfg: str, pcfg: str, rank: int) -> str:
        return os.path.join(self.dir, "verify", key, vcfg, f"{pcfg}__r{rank:04d}.json")

    def e2b_dir(self, cheat: str, i: int) -> str:
        return os.path.join(self.dir, "e2b", "traj", cheat, f"p{i:02d}")

    def e2b_unit(self, vcfg: str, cheat: str, i: int) -> str:
        return os.path.join(self.dir, "e2b", "verify", vcfg, f"{cheat}__p{i:02d}.json")

    # -- produce -----------------------------------------------------------------------------------
    def produce(self, models, dtypes=C.DTYPE_KEYS, retry_failed: bool = False) -> None:
        for key in models:
            ms, jobs = self.models(key), self.jobs(key)
            for cfg in C.machine_configs(self.machine, dtypes):
                if retry_failed:
                    for r, _ in jobs:
                        if os.path.exists(self.fail_path(key, cfg.name, r)):
                            os.remove(self.fail_path(key, cfg.name, r))
                todo = [(r, p) for r, p in jobs if not C.trajectory_done(self.traj_dir(key, cfg.name, r))
                        and not os.path.exists(self.fail_path(key, cfg.name, r))]
                self.log.info("plan", f"produce {key} {cfg.name}", jobs=len(jobs), todo=len(todo))
                if not todo:
                    continue
                self.write_env(f"produce-{key}-{cfg.name}")
                self.ensure_cond(key, [p for _, p in todo])
                try:
                    unet = self.load_unet(key, cfg.settings)
                except Exception as ex:  # noqa: BLE001
                    if not C.is_oom(ex):
                        raise
                    for r, _ in todo:
                        self._fail(key, cfg.name, r, f"OOM while loading: {ex}")
                    C.free_memory()
                    continue
                for k, (r, p) in enumerate(todo, 1):
                    seed = C.job_seed(p)
                    meta = self.traj_meta(key, "honest", cfg.name, cfg.settings, r, p, seed)
                    try:
                        man = self.generate_and_save(key, self.traj_dir(key, cfg.name, r),
                                                     self.den(key, unet, cfg.settings, p), seed, meta, ms.job(p, seed))
                    except Exception as ex:  # noqa: BLE001
                        if not C.is_oom(ex):
                            raise
                        self._fail(key, cfg.name, r, str(ex))
                        C.free_memory()
                        continue
                    self.log.info("produced", f"{key} {cfg.name} r{r}", k=k, n=len(todo), finite=man["finite"],
                                  secs=man["timing"]["generate_s"])
                del unet  # drop our reference first, then free the cache
                C.free_memory()
            self._vae.pop(key, None)
            C.free_memory()

    def _fail(self, key, pcfg, rank, err):
        C.write_json(self.fail_path(key, pcfg, rank), {"status": "oom", "model": key, "config": pcfg, "rank": rank,
                                                        "error": str(err)[:500], "created": C.now_iso()})
        self.log.warn("oom", f"{key} {pcfg} r{rank}: not evaluated (PREREG 0)")

    # -- verify ------------------------------------------------------------------------------------
    def verify(self, models) -> None:
        for key in models:
            ms, jobs = self.models(key), self.jobs(key)
            trajs, waiting = [], []
            for pcfg in C.CONFIGS:
                for r, p in jobs:
                    d = self.traj_dir(key, pcfg, r)
                    if C.trajectory_done(d):
                        trajs.append((pcfg, r, p, d))
                    elif not os.path.exists(self.fail_path(key, pcfg, r)):
                        waiting.append(f"{pcfg}/r{r}")
            for vcfg in C.machine_configs(self.machine):
                tasks = [t for t in trajs if not os.path.exists(self.unit_path(key, vcfg.name, t[0], t[1]))]
                self.log.info("plan", f"verify {key} by {vcfg.name}", trajectories=len(trajs), todo=len(tasks),
                              not_yet_produced=len(waiting))
                if not tasks:
                    continue
                self.write_env(f"verify-{key}-{vcfg.name}")
                self.ensure_cond(key, [t[2] for t in tasks])
                try:
                    unet = self.load_unet(key, vcfg.settings)
                except Exception as ex:  # noqa: BLE001
                    if not C.is_oom(ex):
                        raise
                    for pcfg, r, p, d in tasks:
                        self._write_unit(key, vcfg, pcfg, r, p, d, None, [], "oom", f"OOM while loading: {ex}", 0.0)
                    C.free_memory()
                    continue
                sched = ms.schedule()
                for k, (pcfg, r, p, d) in enumerate(tasks, 1):
                    man, states, _ = C.load_trajectory(d, verify=True, need_image=False)
                    t0, status, err, rows = time.time(), "ok", None, []
                    try:
                        rows = C.verify_steps(self.den(key, unet, vcfg.settings, p), sched, C.job_seed(p), states)
                    except Exception as ex:  # noqa: BLE001
                        if not C.is_oom(ex):
                            raise
                        status, err = "oom", str(ex)[:500]
                        C.free_memory()
                    u = self._write_unit(key, vcfg, pcfg, r, p, d, man, rows, status, err, time.time() - t0)
                    self.log.info("verified", f"{key} {pcfg} r{r} by {vcfg.name}", k=k, n=len(tasks), status=status,
                                  max_rel_eps=(u["summary"] or {}).get("max_rel_eps"))
                del unet  # drop our reference first, then free the cache
                C.free_memory()
    def _write_unit(self, key, vcfg, pcfg, r, p, d, man, rows, status, err, secs) -> dict:
        u = {"schema": VERIFY_SCHEMA, "experiment": "e2", "model": key, "rank": r, "prompt": p,
             "seed": C.job_seed(p), "producer_config": pcfg, "producer_machine": pcfg.split("-")[0],
             "verifier_config": vcfg.as_dict(), "verifier_runtime": self.rt(key, vcfg.settings).as_dict(),
             "verifier_machine": self.machine, "verifier_gpu": self.gpu, "producer_gpu": man["gpu"] if man else None,
             "mode": self.mode, "model_info": self.models(key).describe(),
             "trajectory": {"path": self.rel(d), "manifest_sha256": C.manifest_sha256(d),
                            "merkle_root": man["merkle_root"] if man else None,
                            "finite": man["finite"] if man else None},
             "status": status, "error": err, "steps": rows, "summary": C.rows_summary(rows) if rows else None,
             "timing": {"verify_s": secs}, "created": C.now_iso(), "code_sha256": self.code["combined"]}
        C.write_json(self.unit_path(key, vcfg.name, pcfg, r), u)
        return u

    # -- E2b: re-generate the gate's cheat trajectories (machine A) --------------------------------------
    def e2b_regen(self, gate_out: str | None = None) -> None:
        if self.machine != "A":
            raise C.RefusedError("E2b cheat trajectories are generated on machine A under R (PREREG 2)")
        gate_out = gate_out or os.path.join(self.root, "gate")
        if not os.path.exists(os.path.join(gate_out, "prompts.json")):
            raise C.RefusedError(f"{gate_out}/prompts.json missing: the gate prompts stage has not run")
        g = G.Runner(gate_out, "sd15", "A", dry=self.dry)  # the gate's own model access, settings and decode path
        n = min(E2B_N, g.n, self.limit or E2B_N)
        todo = {c: [i for i in range(n) if not C.trajectory_done(self.e2b_dir(c, i))] for c, _, _ in E2B_CHEATS}
        self.log.info("plan", "e2b-regen", gate_out=gate_out, prompts=n, todo=sum(len(v) for v in todo.values()),
                      why="gate_run.py does not save cheat trajectories; re-generating with the gate's settings/seeds")
        if not any(todo.values()):
            return
        self.write_env("e2b-regen")
        g.conditioning()
        sched = g.sched["euler_a"]
        for cheat, group, gate_name in E2B_CHEATS:
            if not todo[cheat]:
                continue
            unet, stand_in, eps_factory = self._e2b_unet(g, cheat)
            for i in todo[cheat]:
                p = g.prompts[i]
                seed = G.gate_seed(p)
                d = g.den(unet, g.cs(G.REF), p)
                t0 = time.time()
                st = E.generate(d, sched, seed, g.shape, eps_fn=eps_factory(d) if eps_factory else None)
                t1 = time.time()
                img = self.decode("sd15", st[-1])  # fp32 VAE on this machine's device (fast on the GPU)
                # Cross-check with the gate unit of the same cheat/prompt: rel_final_latent is a float computed from
                # the whole final latent (exact equality <=> same trajectory in practice); the image digest is only
                # comparable when the gate decoded on the same device type.
                gate_unit = g.unit_path(group, "euler_a", gate_name, i)
                gate_full = C.read_json(gate_unit)["full"] if os.path.exists(gate_unit) else None
                try:
                    rel_final = E.rel_l2(g.ref_states("euler_a", i)[-1], st[-1])
                except FileNotFoundError:  # gate reference missing: nothing to compare with
                    rel_final, gate_full = None, None
                latent_match = None if gate_full is None else rel_final == gate_full["rel_final_latent"]
                reldiff = (abs(rel_final - gate_full["rel_final_latent"]) / max(abs(gate_full["rel_final_latent"]), 1e-30)
                           if gate_full is not None else None)
                gate_sha = gate_full["image_sha256"] if gate_full else None
                regen_sha = image_digest(img).hex()
                image_match = regen_sha == gate_sha if (gate_full and g.vae_device == self.device) else None
                # PREREG 2: consistent when the relative difference of the final-latent statistic is <= 1e-4;
                # larger differences go to docs/PREREG_DEVIATIONS.md. Exact equality is kept separately.
                match = (reldiff <= E2B_MATCH_RELDIFF) if reldiff is not None else image_match
                job = {"protocol": "vgen-v1", "model": f"{g.m['repo']}@{g.m['rev']}", "unet_variant": g.m["variant"],
                       "prompt": p, "negative": "", "seed": seed, "sampler": "euler_a", "eta": 1.0, "num_steps": g.T,
                       "guidance": g.m["cfg"], "shape": list(g.shape), "vae_decode": "float32"}
                meta = {"experiment": "e2b", "role": "cheat", "cheat": cheat, "gate_group": group,
                        "gate_setting": gate_name, "machine": "A", "gpu": self.gpu, "mode": self.mode,
                        "regenerated": True, "stand_in": stand_in,
                        "model": {"key": "sd15", "repo": g.m["repo"], "rev": g.m["rev"], "res": g.m["res"],
                                  "steps": g.T, "cfg": g.m["cfg"], "gate_dry": self.dry},
                        "config": {"name": "A-R(gate)", "settings": G.REF.as_dict(), "runtime": g.cs(G.REF).as_dict()},
                        "prompt": {"gate_index": i, "rank": i + 1 if not self.dry else None, "text": p},
                        "seed": seed, "sampler": "euler_a", "eta": 1.0, "num_steps": g.T, "guidance": g.m["cfg"],
                        "shape": list(g.shape), "vae_decode": {"dtype": "float32", "device": self.device},
                        "gate_unit": os.path.relpath(gate_unit, self.root).replace("\\", "/"),
                        "gate_rel_final_latent": gate_full["rel_final_latent"] if gate_full else None,
                        "regen_rel_final_latent": rel_final, "gate_latent_exact": latent_match,
                        "gate_rel_final_latent_reldiff": reldiff, "gate_match_threshold": E2B_MATCH_RELDIFF,
                        "gate_image_sha256": gate_sha, "regen_image_digest": regen_sha, "gate_image_match": image_match,
                        "gate_vae_device": g.vae_device, "gate_match": match,
                        "timing": {"generate_s": t1 - t0, "decode_s": time.time() - t1},
                        "code_sha256": self.code["combined"]}
                C.save_trajectory(self.e2b_dir(cheat, i), st, img, meta, job)
                (self.log.info if match is not False else self.log.warn)(
                    "e2b_regen", f"{cheat} p{i}", gate_match=match, rel_final_reldiff=reldiff,
                    exact=latent_match,
                    note=("consistent with the gate run (relative difference <= 1e-4)" if match else
                          "no gate unit to compare" if match is None else
                          "relative difference > 1e-4 from the gate run: record in docs/PREREG_DEVIATIONS.md"))
            del unet
            C.free_memory()

    def _e2b_unet(self, g, cheat):
        """Build a cheat UNet exactly as gate_run.Runner.run_A does (dry run: the gate dry run's stand-ins)."""
        if self.mode == "dry":
            C.wait_for_memory(8.0, self.log)
        if cheat == "skip_even":
            return g.load_unet(G.REF), None, gate_skip_even(g.sched["euler_a"])
        if cheat == "S1":
            repo, rev, variant = g.m["swaps"][0]
            if self.dry:
                u = g.load_unet(G.REF)
                Mo.random_lora_(u, 0.1, seed=100)  # the gate dry run's stand-in for swap S1
                return u, "gate dry-run stand-in: random_lora_(0.1, seed=100)", None
            return g.load_unet(G.REF, repo=repo, rev=rev, variant=variant), None, None
        if cheat == "lcm_lora_0.5":
            if self.dry:  # the gate dry run skips LCM; a labelled random-LoRA stand-in keeps the pipeline exercised
                u = g.load_unet(G.REF)
                Mo.random_lora_(u, 0.05, rank=8, seed=500)
                return u, "dry-run stand-in for LCM-LoRA 0.5: random_lora_(0.05, rank 8, seed=500)", None
            return E.configure_unet(g.hub.lcm_unet(0.5), g.cs(G.REF)), None, None
        if cheat == "int8":
            u = g.load_unet(G.REF)
            Mo.fake_int8_(u)  # after the fp16 cast, as in the gate
            return u, None, None
        raise ValueError(cheat)

    def e2b_verify(self) -> None:
        trajs = []
        for cheat, _, _ in E2B_CHEATS:
            for d in sorted(glob.glob(os.path.join(self.dir, "e2b", "traj", cheat, "p*"))):
                if C.trajectory_done(d):
                    trajs.append((cheat, int(os.path.basename(d)[1:]), d))
        for vcfg in C.machine_configs(self.machine):
            tasks = [t for t in trajs if not os.path.exists(self.e2b_unit(vcfg.name, t[0], t[1]))]
            self.log.info("plan", f"e2b-verify by {vcfg.name}", trajectories=len(trajs), todo=len(tasks))
            if not tasks:
                continue
            self.write_env(f"e2b-verify-{vcfg.name}")
            mans = {t: C.read_json(os.path.join(t[2], C.MANIFEST_FILE)) for t in tasks}
            self.ensure_cond("sd15", [m["prompt"]["text"] for m in mans.values()])
            unet = self.load_unet("sd15", vcfg.settings)
            for k, t in enumerate(tasks, 1):
                cheat, i, d = t
                man, states, _ = C.load_trajectory(d, verify=True, need_image=False)
                p, seed = man["prompt"]["text"], man["seed"]
                if seed != G.gate_seed(p):
                    raise C.RefusedError(f"{d}: seed does not match gate_seed(prompt)")
                sched = E.make_schedule("euler_a", man["num_steps"], eta=1.0)
                t0, status, err, rows = time.time(), "ok", None, []
                try:
                    rows = C.verify_steps(self.den("sd15", unet, vcfg.settings, p), sched, seed, states)
                except Exception as ex:  # noqa: BLE001
                    if not C.is_oom(ex):
                        raise
                    status, err = "oom", str(ex)[:500]
                    C.free_memory()
                u = {"schema": E2B_VERIFY_SCHEMA, "experiment": "e2b", "cheat": cheat, "gate_setting": man["gate_setting"],
                     "gate_index": i, "rank": man["prompt"]["rank"], "prompt": p, "seed": seed,
                     "verifier_config": vcfg.as_dict(), "verifier_runtime": self.rt("sd15", vcfg.settings).as_dict(),
                     "verifier_machine": self.machine, "verifier_gpu": self.gpu, "producer_gpu": man["gpu"],
                     "mode": self.mode,
                     "trajectory": {"path": self.rel(d), "manifest_sha256": C.manifest_sha256(d),
                                    "merkle_root": man["merkle_root"], "gate_match": man["gate_match"],
                                    "stand_in": man["stand_in"]},
                     "status": status, "error": err, "steps": rows, "summary": C.rows_summary(rows) if rows else None,
                     "timing": {"verify_s": time.time() - t0}, "created": C.now_iso(),
                     "code_sha256": self.code["combined"]}
                C.write_json(self.e2b_unit(vcfg.name, cheat, i), u)
                self.log.info("verified", f"e2b {cheat} p{i} by {vcfg.name}", k=k, n=len(tasks), status=status,
                              max_rel_eps=(u["summary"] or {}).get("max_rel_eps"))
            del unet  # drop our reference first, then free the cache
            C.free_memory()
    # -- summary / status -----------------------------------------------------------------------------
    def summary(self) -> dict:
        from exp.cert_run import load_frozen_tau, tau_list

        try:
            table, tau_sha = load_frozen_tau(self.root)
            tau = tau_list(table)
        except C.RefusedError:
            table, tau_sha, tau = None, None, None
        pairs = []
        for key in ("sd15", "sdxl"):
            for vdir in sorted(glob.glob(os.path.join(self.dir, "verify", key, "*"))):
                vcfg = os.path.basename(vdir)
                by_p = {}
                for f in sorted(glob.glob(os.path.join(vdir, "*.json"))):
                    u = C.read_json(f)
                    by_p.setdefault(u["producer_config"], []).append(u)
                for pcfg, us in sorted(by_p.items()):
                    ok = [u for u in us if u["status"] == "ok"]
                    vals = [C.fnum(r["rel_eps"]) for u in ok for r in u["steps"]]
                    fin = [v for v in vals if np.isfinite(v)]
                    row = {"model": key, "producer": pcfg, "verifier": vcfg, "n_units": len(us), "n_ok": len(ok),
                           "n_nonfinite_steps": len(vals) - len(fin),
                           "max": max(vals) if vals else None, "p99": float(np.quantile(fin, 0.99)) if fin else None,
                           "median": float(np.median(fin)) if fin else None}
                    if key == "sd15" and tau and ok and len(ok[0]["steps"]) == len(tau):
                        ratios = [C.fnum(r["rel_eps"]) / tau[r["step"] - 1] for u in ok for r in u["steps"]]
                        row.update(max_ratio_to_tau=max(ratios),
                                   job_accept_rate=sum(not C.exceed_steps(u["steps"], tau) for u in ok) / len(ok))
                    pairs.append(row)
        e2b = []
        for vdir in sorted(glob.glob(os.path.join(self.dir, "e2b", "verify", "*"))):
            vcfg = os.path.basename(vdir)
            by_c = {}
            for f in sorted(glob.glob(os.path.join(vdir, "*.json"))):
                u = C.read_json(f)
                by_c.setdefault(u["cheat"], []).append(u)
            for cheat, us in sorted(by_c.items()):
                ok = [u for u in us if u["status"] == "ok"]
                row = {"cheat": cheat, "verifier": vcfg, "n_units": len(us), "n_ok": len(ok),
                       "gate_match": [u["trajectory"]["gate_match"] for u in ok].count(True),
                       "median_rel_eps": float(np.median([C.fnum(r["rel_eps"]) for u in ok for r in u["steps"]]))
                       if ok else None}
                if tau and ok and len(ok[0]["steps"]) == len(tau):
                    T = len(tau)
                    det = [sum(s in C.exceed_steps(u["steps"], tau) for u in ok) / len(ok) for s in range(1, T + 1)]
                    row.update(detect_rate_per_step=det, detect_rate_mean=float(np.mean(det)))
                e2b.append(row)
        doc = {"schema": SUMMARY_SCHEMA, "created": C.now_iso(), "tau_table_sha256": tau_sha, "pairs": pairs,
               "e2b": e2b, "note": "runner summary; tau ratios only for SD1.5 (E3 calibrates SD1.5 R* only)"}
        C.write_json(os.path.join(self.dir, "summary.json"), doc, indent=1)
        L = ["# E2 精度接受矩阵：运行器汇总（自动生成；最终分析以 W4 为准）", "",
             f"- 容差表：{tau_sha or '未冻结（只列 rel_eps 统计）'}；SDXL 没有 τ_s（E3 只标定 SD1.5 R*）", "",
             "| 模型 | 生成 | 复算 | 单元 | 正常 | 最大 | 99% 分位 | 中位数 | 最大/τ_s | 作业接受率 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
        f = lambda v, s=".2e": "—" if v is None else format(v, s)  # noqa: E731
        for r in pairs:
            L.append(f"| {r['model']} | {r['producer']} | {r['verifier']} | {r['n_units']} | {r['n_ok']} | {f(r['max'])} | "
                     f"{f(r['p99'])} | {f(r['median'])} | {f(r.get('max_ratio_to_tau'), '.3f')} | "
                     f"{f(r.get('job_accept_rate'), '.2f')} |")
        L += ["", "| 作弊 | 复算 | 单元 | 与关卡图像一致 | rel_eps 中位数 | 逐步检出率（平均） |", "|---|---|---|---|---|---|"]
        for r in e2b:
            L.append(f"| {r['cheat']} | {r['verifier']} | {r['n_units']} | {r['gate_match']} | {f(r['median_rel_eps'])} | "
                     f"{f(r.get('detect_rate_mean'), '.3f')} |")
        with open(os.path.join(self.dir, "E2_SUMMARY.md"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(L) + "\n")
        self.log.info("summary", pairs=len(pairs), e2b=len(e2b))
        return doc

    def status(self) -> dict:
        out = {}
        for key in ("sd15", "sdxl"):
            jobs = self.jobs(key)
            for pcfg in C.CONFIGS:
                out[f"{key}/traj/{pcfg}"] = sum(C.trajectory_done(self.traj_dir(key, pcfg, r)) for r, _ in jobs)
            for vcfg in C.CONFIGS:
                out[f"{key}/verify/{vcfg}"] = len(glob.glob(os.path.join(self.dir, "verify", key, vcfg, "*.json")))
            out[f"{key}/expected_traj_per_cfg"] = len(jobs)
        for cheat, _, _ in E2B_CHEATS:
            out[f"e2b/traj/{cheat}"] = sum(C.trajectory_done(d) for d in glob.glob(os.path.join(self.dir, "e2b", "traj",
                                                                                                  cheat, "p*")))
        for vcfg in C.CONFIGS:
            out[f"e2b/verify/{vcfg}"] = len(glob.glob(os.path.join(self.dir, "e2b", "verify", vcfg, "*.json")))
        for k, v in out.items():
            print(f"{k:32s} {v}")
        return out


def plan(machine: str, n15: int = 20, nxl: int = 10, T: int = 30, n_e2b: int = E2B_N) -> list[dict]:
    """CFG-call counts per stage on one machine (smoke projection; docs/RUNNERS.md)."""
    out = []
    for key, n in (("sd15", n15), ("sdxl", nxl)):
        out.append({"stage": f"e2_produce_{key}", "model": key, "calls": {d: n * T for d in C.DTYPE_KEYS},
                    "decodes": 3 * n, "decode_kind": "runner", "loads": 3})
        out.append({"stage": f"e2_verify_{key}", "model": key, "calls": {d: 6 * n * T for d in C.DTYPE_KEYS},
                    "decodes": 0, "decode_kind": "runner", "loads": 3})
    if machine == "A":
        out.append({"stage": "e2b_regen", "model": "sd15", "decodes": 4 * n_e2b, "decode_kind": "runner", "loads": 4,
                    "calls": {"S1": n_e2b * T, "lcm": n_e2b * T, "int8": n_e2b * T, "skip_even": n_e2b * (T // 2)}})
    out.append({"stage": "e2b_verify", "model": "sd15", "calls": {d: 4 * n_e2b * T for d in C.DTYPE_KEYS},
                "decodes": 0, "decode_kind": "runner", "loads": 3})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["produce", "verify", "e2b-regen", "e2b-verify", "summary", "status"])
    ap.add_argument("--machine", choices=["A", "B"], default="A")
    ap.add_argument("--root", required=True, help="results root on the share, e.g. /root/autodl-fs/vgen/results")
    ap.add_argument("--models", default="sd15,sdxl")
    ap.add_argument("--dtypes", default="fp16,bf16,fp32", help="produce: subset of this machine's generation dtypes")
    ap.add_argument("--gate-out", default=None, help="e2b-regen: gate output dir (default <root>/gate)")
    ap.add_argument("--limit", type=int, default=None, help="first N jobs of each range (rehearsals only)")
    ap.add_argument("--dry", action="store_true", help="CPU rehearsal (local SD1.5 128 px T=4; SDXL = tiny stand-in)")
    ap.add_argument("--retry-failed", action="store_true", help="produce: retry jobs recorded as OOM")
    a = ap.parse_args(argv)
    models = [m for m in a.models.split(",") if m]
    dtypes = tuple(d for d in a.dtypes.split(",") if d)

    def go():
        mx = Matrix(a.root, a.machine, "dry" if a.dry else "real", a.limit, phase=a.phase,
                    need_gpu=a.phase not in ("summary", "status"))
        if a.phase == "produce":
            mx.produce(models, dtypes, a.retry_failed)
        elif a.phase == "verify":
            mx.verify(models)
        elif a.phase == "e2b-regen":
            mx.e2b_regen(a.gate_out)
        elif a.phase == "e2b-verify":
            mx.e2b_verify()
        elif a.phase == "summary":
            mx.summary()
        else:
            mx.status()

    return C.run_cli(go)


if __name__ == "__main__":
    sys.exit(main())

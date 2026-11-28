"""E3: certification of the main precision tier R* (docs/PREREG_ADDENDUM.md section 1). SD1.5 only.

Phases (the queue scripts run them on machine A and B in order and wait for the other machine where needed):
    calib-produce  generate the 40 calibration jobs (ranks 101-140) under R* on this machine
    calib-verify   recompute every step of the OTHER machine's calibration trajectories (cross) and of this machine's
                   own (same-machine noise floor, report only); fp32 VAE cross-decode of the other machine's final latent
    freeze-tau     M_s = max over both cross directions of rel_eps at step s; tau_s = 3 M_s (c = 2 kept for the
                   sensitivity analysis); tau_img = 3 x max 8x8-block error of the calibration cross-decodes.
                   Writes e3/tau/tau_table.json + tau_table.sha256 (read-only) and never overwrites an existing table.
    test-produce   the 300 test jobs (ranks 141-440); refuses unless the tau table is frozen
    test-verify    cross recomputation of the other machine's test trajectories + VAE cross-decode; refuses unless the
                   table is frozen; every unit records the table's SHA-256 and the exceeded steps
    report         false penalties, one-sided 95% Clopper-Pearson bound, per-direction / per-step exceedances, image
                   check (runner summary; the W4 analysis owns the final numbers)
    status         coverage table

    python exp/cert_run.py <phase> --machine A --root /root/autodl-fs/vgen/results [--limit N] [--dry]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import stat
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from exp import common as C  # noqa: E402  (sets CUDA_VISIBLE_DEVICES="" when --dry is given)

import numpy as np  # noqa: E402

from vgen import engine as E  # noqa: E402
from vgen.spec import image_digest  # noqa: E402

KEY = "sd15"
SPLITS = {"calib": "e3_calib", "test": "e3_test"}
VERIFY_SCHEMA = "vgen-w2-e3-verify-v1"
TAU_SCHEMA = "vgen-w2-e3-tau-v1"
REPORT_SCHEMA = "vgen-w2-e3-report-v1"
C_MAIN, C_SENS = 3.0, 2.0  # PREREG 1: tau_s = 3 M_s; c = 2 report only


# ----------------------------------------------------------------------------------------------
# The frozen tau table
# ----------------------------------------------------------------------------------------------
def tau_paths(root: str) -> tuple[str, str, str]:
    d = os.path.join(root, "e3", "tau")
    return os.path.join(d, "tau_table.json"), os.path.join(d, "tau_table.sha256"), os.path.join(d, "FREEZE.lock")


def load_frozen_tau(root: str) -> tuple[dict, str]:
    """-> (table, sha256). Raises RefusedError unless the table exists and matches its recorded SHA-256."""
    table_p, sha_p, _ = tau_paths(root)
    if not os.path.exists(table_p):
        raise C.RefusedError(f"tau table not frozen ({table_p} missing): run `cert_run.py freeze-tau` first")
    with open(table_p, "rb") as f:
        data = f.read()
    sha = C.sha256_bytes(data)
    if not os.path.exists(sha_p):
        raise C.RefusedError(f"{sha_p} missing: the table is not frozen (re-run freeze-tau to record its hash)")
    with open(sha_p, encoding="utf-8") as f:
        recorded = (f.read().split() or [""])[0]
    if recorded != sha:
        raise C.RefusedError(f"tau table SHA-256 {sha} != recorded {recorded}: the table was changed after freezing")
    table = json.loads(data)
    if table.get("schema") != TAU_SCHEMA:
        raise C.RefusedError(f"unexpected tau table schema {table.get('schema')!r}")
    return table, sha


def tau_list(table: dict, key: str = "tau") -> list[float]:
    return [C.fnum(v) for v in table[key]]


def _read_only(path: str) -> None:
    os.chmod(path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)


# ----------------------------------------------------------------------------------------------
class Cert(C.Experiment):
    name = "e3"

    def jobs(self, split: str) -> list[tuple[int, str]]:
        return C.select_ranks(self.ranked, SPLITS[split], self.limit)

    def traj_dir(self, split: str, machine: str, rank: int) -> str:
        return os.path.join(self.dir, "traj", split, machine, f"r{rank:04d}")

    def fail_path(self, split: str, machine: str, rank: int) -> str:
        return os.path.join(self.dir, "traj", split, machine, f"r{rank:04d}.failed.json")

    def unit_path(self, split: str, verifier: str, producer: str, rank: int) -> str:
        return os.path.join(self.dir, "verify", split, f"{verifier}_verifies_{producer}", f"r{rank:04d}.json")

    # -- produce -----------------------------------------------------------------------------------
    def produce(self, split: str, retry_failed: bool = False) -> None:
        tau_sha = load_frozen_tau(self.root)[1] if split == "test" else None
        cfg = C.rstar_config(self.machine)
        cs, ms = cfg.settings, self.models(KEY)
        jobs = self.jobs(split)
        if retry_failed:
            for r, _ in jobs:
                if os.path.exists(self.fail_path(split, self.machine, r)):
                    os.remove(self.fail_path(split, self.machine, r))
        todo = [(r, p) for r, p in jobs if not C.trajectory_done(self.traj_dir(split, self.machine, r))
                and not os.path.exists(self.fail_path(split, self.machine, r))]
        self.log.info("plan", f"{split}-produce", jobs=len(jobs), todo=len(todo), config=cfg.name)
        if not todo:
            return
        self.write_env(f"{split}-produce")
        self.ensure_cond(KEY, [p for _, p in todo])
        unet = self.load_unet(KEY, cs)
        for k, (r, p) in enumerate(todo, 1):
            seed = C.job_seed(p)
            meta = self.traj_meta(KEY, "honest", cfg.name, cs, r, p, seed, split=split,
                                  extra={"tau_table_sha256": tau_sha})
            try:
                man = self.generate_and_save(KEY, self.traj_dir(split, self.machine, r), self.den(KEY, unet, cs, p),
                                             seed, meta, ms.job(p, seed))
            except Exception as ex:  # noqa: BLE001
                if not C.is_oom(ex):
                    raise
                C.write_json(self.fail_path(split, self.machine, r), {"status": "oom", "rank": r, "error": str(ex)[:500],
                                                                      "created": C.now_iso(), "config": cfg.name})
                self.log.warn("oom", f"{split} r{r}: recorded as not evaluated")
                C.free_memory()
                continue
            self.log.info("produced", f"{split} r{r}", k=k, n=len(todo), finite=man["finite"],
                          secs=man["timing"]["generate_s"])
        del unet  # drop our reference first, then free the cache
        C.free_memory()
    # -- verify ------------------------------------------------------------------------------------
    def verify(self, split: str, same_machine: bool | None = None) -> None:
        tau, tau_sha = (None, None)
        if split == "test":
            table, tau_sha = load_frozen_tau(self.root)
            tau = {"c3": tau_list(table), "c2": tau_list(table, "tau_c2"), "img": C.fnum(table["tau_img"])}
        same = (split == "calib") if same_machine is None else same_machine
        cfg = C.rstar_config(self.machine)
        cs, ms = cfg.settings, self.models(KEY)
        directions = [(C.other_machine(self.machine), "cross")] + ([(self.machine, "same")] if same else [])
        tasks, waiting = [], []
        for producer, kind in directions:
            for r, p in self.jobs(split):
                up = self.unit_path(split, self.machine, producer, r)
                if os.path.exists(up):
                    continue
                tdir = self.traj_dir(split, producer, r)
                if C.trajectory_done(tdir):
                    tasks.append((producer, kind, r, p, tdir, up))
                else:
                    waiting.append(f"{producer}/r{r}")
        self.log.info("plan", f"{split}-verify", tasks=len(tasks), not_yet_produced=len(waiting),
                      directions=[f"{self.machine} verifies {p} ({k})" for p, k in directions])
        if not tasks:
            return
        self.write_env(f"{split}-verify")
        self.ensure_cond(KEY, [t[3] for t in tasks])
        unet, sched = self.load_unet(KEY, cs), ms.schedule()
        for k, (producer, kind, r, p, tdir, up) in enumerate(tasks, 1):
            man, states, img = C.load_trajectory(tdir, verify=True)
            seed = C.job_seed(p)
            if man["seed"] != seed or man["prompt"]["text"] != p:
                raise C.RefusedError(f"{tdir}: manifest prompt/seed do not match rank {r}")
            t0 = time.time()
            rows, vae, status, err = [], None, "ok", None
            try:
                rows = C.verify_steps(self.den(KEY, unet, cs, p), sched, seed, states)
                t1 = time.time()
                if kind == "cross":
                    mine = self.decode(KEY, states[-1])
                    vae = {**E.image_errors(img, mine, patch=8), "identical": bool(np.array_equal(img, mine)),
                           "producer_image_digest": man["image_digest"], "verifier_image_digest": image_digest(mine).hex(),
                           "decode_s": time.time() - t1}
            except Exception as ex:  # noqa: BLE001
                if not C.is_oom(ex):
                    raise
                status, err, rows = "oom", str(ex)[:500], []
                C.free_memory()
            unit = {"schema": VERIFY_SCHEMA, "experiment": "e3", "split": split, "kind": kind,
                    "verifier": self.machine, "producer": producer, "rank": r, "prompt": p, "seed": seed,
                    "verifier_config": cfg.as_dict(), "verifier_runtime": self.rt(KEY, cs).as_dict(),
                    "verifier_gpu": self.gpu, "producer_gpu": man["gpu"], "mode": self.mode,
                    "model": ms.describe(),
                    "trajectory": {"path": self.rel(tdir), "manifest_sha256": C.manifest_sha256(tdir),
                                   "merkle_root": man["merkle_root"], "finite": man["finite"]},
                    "status": status, "error": err, "steps": rows,
                    "summary": C.rows_summary(rows) if rows else None, "vae_cross": vae,
                    "tau_table_sha256": tau_sha,
                    "exceed_steps": C.exceed_steps(rows, tau["c3"]) if tau and rows else None,
                    "exceed_steps_c2": C.exceed_steps(rows, tau["c2"]) if tau and rows else None,
                    "image_exceeds_tau_img": (C.fnum(vae["local_max"]) > tau["img"]) if tau and vae else None,
                    "timing": {"verify_s": time.time() - t0}, "created": C.now_iso(),
                    "code_sha256": self.code["combined"]}
            C.write_json(up, unit)
            s = unit["summary"] or {}
            self.log.info("verified", f"{split} {self.machine}<-{producer} r{r} ({kind})", k=k, n=len(tasks),
                          status=status, max_rel_eps=s.get("max_rel_eps"),
                          local_max=vae["local_max"] if vae else None,
                          exceed=len(unit["exceed_steps"]) if unit["exceed_steps"] is not None else None)
        del unet  # drop our reference first, then free the cache
        C.free_memory()
    # -- freeze ------------------------------------------------------------------------------------
    def freeze_tau(self, allow_incomplete: bool = False) -> tuple[dict, str, bool]:
        """-> (table, sha, created). An existing table is never rewritten (only checked)."""
        table_p, sha_p, lock_p = tau_paths(self.root)
        if os.path.exists(table_p):
            if not os.path.exists(sha_p):  # crashed between writing the table and its hash: record the hash only
                with open(table_p, "rb") as f:
                    sha = C.sha256_bytes(f.read())
                with open(sha_p, "w", encoding="utf-8") as f:
                    f.write(f"{sha} *tau_table.json\n{C.now_iso()} (hash recorded after an interrupted freeze)\n")
                _read_only(sha_p)
            table, sha = load_frozen_tau(self.root)
            self.log.info("already_frozen", "existing table kept, not recomputed", sha256=sha)
            return table, sha, False
        if self.mode == "real" and self.limit:
            raise C.RefusedError("a real tau table must use all 40 calibration jobs (--limit is for dry runs only)")
        units, missing, bad = [], [], []
        for r, _ in self.jobs("calib"):
            for verifier, producer in (("B", "A"), ("A", "B")):
                up = self.unit_path("calib", verifier, producer, r)
                if not os.path.exists(up):
                    missing.append(f"{producer}->{verifier} r{r}")
                    continue
                u = C.read_json(up)
                if u["status"] != "ok" or not u["steps"]:
                    bad.append(f"{producer}->{verifier} r{r} ({u['status']})")
                    continue
                units.append((up, u))
        if (missing or bad) and not allow_incomplete:
            raise C.RefusedError(f"calibration incomplete: {len(missing)} cross units missing, {len(bad)} not ok "
                                 f"(first: {(missing + bad)[:5]}); freeze needs every cross unit (or --allow-incomplete)")
        if not units:
            raise C.RefusedError("no calibration cross units at all")
        T = len(units[0][1]["steps"])
        M = [max(C.fnum(u["steps"][s - 1]["rel_eps"]) for _, u in units) for s in range(1, T + 1)]
        img = [C.fnum(u["vae_cross"]["local_max"]) for _, u in units if u.get("vae_cross")]
        m_img = max(img) if img else None
        floor = {}
        for machine in ("A", "B"):
            same = []
            for r, _ in self.jobs("calib"):
                up = self.unit_path("calib", machine, machine, r)
                if os.path.exists(up):
                    u = C.read_json(up)
                    if u["status"] == "ok" and u["steps"]:
                        same.append(u)
            floor[machine] = {"n_units": len(same), "max_per_step": [max(C.fnum(u["steps"][s - 1]["rel_eps"])
                                                                         for u in same) for s in range(1, T + 1)]
                              if same else None}
        table = {"schema": TAU_SCHEMA, "created": C.now_iso(), "frozen_by_machine": self.machine, "mode": self.mode,
                 "limit": self.limit, "model": self.models(KEY).describe(),
                 "rule": "M_s = max over both cross directions (A->B, B->A) of rel_eps at step s; tau = 3 M_s; "
                         "tau_c2 = 2 M_s (sensitivity, report only); tau_img = 3 x max local_max of the cross-decodes",
                 "c_main": C_MAIN, "c_sensitivity": C_SENS, "num_steps": T,
                 "M_s": M, "tau": [C_MAIN * m for m in M], "tau_c2": [C_SENS * m for m in M],
                 "nonfinite_steps": [s for s, m in enumerate(M, 1) if not math.isfinite(m)],
                 "valid_for_e4": all(math.isfinite(m) for m in M),
                 "M_img_local_max": m_img, "tau_img": C_MAIN * m_img if m_img is not None else None,
                 "calibration": {"ranks": [r for r, _ in self.jobs("calib")], "n_cross_units": len(units),
                                 "missing": missing, "not_ok": bad, "allow_incomplete": allow_incomplete},
                 "noise_floor_same_machine": floor,
                 "inputs": [{"path": self.rel(up), "sha256": C.file_sha256(up)} for up, _ in units],
                 "code_sha256": self.code["combined"], "frozen_docs": C.frozen_doc_hashes()}
        data = json.dumps(C.jsonable(table), indent=1, ensure_ascii=False, allow_nan=False).encode("utf-8")
        os.makedirs(os.path.dirname(table_p), exist_ok=True)
        try:  # exclusive: only one freeze can ever succeed, even if two processes race
            fd = os.open(lock_p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise C.RefusedError(f"{lock_p} exists but the table does not: an earlier freeze was interrupted; "
                                 "inspect and delete the lock by hand (log it as a deviation)") from None
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"frozen by machine {self.machine} at {C.now_iso()}\n")
        C.write_bytes_atomic(table_p, data)
        sha = C.sha256_bytes(data)
        with open(sha_p, "w", encoding="utf-8") as f:
            f.write(f"{sha} *tau_table.json\n{table['created']}\n")
        for p in (table_p, sha_p):
            _read_only(p)
        self.log.info("frozen", sha256=sha, n_units=len(units), tau_min=min(table["tau"]), tau_max=max(table["tau"]),
                      tau_img=table["tau_img"], incomplete=bool(missing or bad))
        return table, sha, True

    # -- report ------------------------------------------------------------------------------------
    def report(self) -> dict:
        table, sha = load_frozen_tau(self.root)
        dirs = {"A->B": ("B", "A"), "B->A": ("A", "B")}  # producer->verifier : (verifier, producer)
        T = table["num_steps"]
        per_dir = {d: {"n_units": 0, "n_ok": 0, "n_traj_exceed": 0, "n_traj_exceed_c2": 0, "n_img_exceed": 0,
                       "exceed_per_step": [0] * T, "exceed_per_step_c2": [0] * T, "max_rel_eps": None,
                       "max_ratio_to_tau": None, "max_local_max": None} for d in dirs}
        jobs_complete, pen, pen2, pen_img, penalized = 0, 0, 0, 0, []
        tau3 = tau_list(table)
        n3 = n2 = n_img = 0
        partial = []
        for r, _ in self.jobs("test"):
            got = {}
            for d, (v, p) in dirs.items():
                up = self.unit_path("test", v, p, r)
                if not os.path.exists(up):
                    continue
                u = C.read_json(up)
                st = per_dir[d]
                st["n_units"] += 1
                if u["status"] != "ok":
                    continue
                if u.get("tau_table_sha256") != sha:
                    raise C.RefusedError(f"{up} was verified against a different tau table")
                st["n_ok"] += 1
                got[d] = u
                ex, ex2 = u["exceed_steps"], u["exceed_steps_c2"]
                st["n_traj_exceed"] += bool(ex)
                st["n_traj_exceed_c2"] += bool(ex2)
                for s in ex:
                    st["exceed_per_step"][s - 1] += 1
                for s in ex2:
                    st["exceed_per_step_c2"][s - 1] += 1
                vals = [C.fnum(x["rel_eps"]) for x in u["steps"]]
                st["max_rel_eps"] = max(vals + ([st["max_rel_eps"]] if st["max_rel_eps"] is not None else []))
                ratios = [v / t for v, t in zip(vals, tau3) if t > 0]
                if ratios:
                    st["max_ratio_to_tau"] = max(ratios + ([st["max_ratio_to_tau"]] if st["max_ratio_to_tau"]
                                                          is not None else []))
                if u.get("vae_cross"):
                    lm = C.fnum(u["vae_cross"]["local_max"])
                    st["max_local_max"] = max(lm, st["max_local_max"] if st["max_local_max"] is not None else lm)
                    st["n_img_exceed"] += bool(u["image_exceeds_tau_img"])
            # PREREG 4.3: a job with a missing direction (absent or OOM) is left out of n, unless a direction that is
            # present already shows a false penalty -- then it counts, as penalised. Each criterion (c = 3, c = 2,
            # image) applies the rule on its own, so the three n can differ.
            missing_dirs = [d for d in dirs if d not in got]
            ex3 = any(g["exceed_steps"] for g in got.values())
            ex2 = any(g["exceed_steps_c2"] for g in got.values())
            exi = any(bool(g["image_exceeds_tau_img"]) for g in got.values())
            if not missing_dirs:
                jobs_complete += 1
            else:
                partial.append({"rank": r, "present": sorted(got), "missing": missing_dirs, "exceeded_c3": ex3,
                                "exceeded_c2": ex2, "exceeded_img": exi})
            if not missing_dirs or ex3:
                n3 += 1
                pen += ex3
                if ex3:
                    penalized.append(r)
            if not missing_dirs or ex2:
                n2 += 1
                pen2 += ex2
            if not missing_dirs or exi:
                n_img += 1
                pen_img += exi
        rep = {"schema": REPORT_SCHEMA, "created": C.now_iso(), "tau_table_sha256": sha, "mode": self.mode,
               "n_test_jobs": len(self.jobs("test")), "n_jobs_complete": jobs_complete,
               "n_jobs_counted": n3, "partial_jobs": partial,
               "missing_rule": "PREREG 4.3: a job with a missing direction counts only if a present direction "
                               "already exceeds (then as penalised); applied separately per criterion",
               "false_penalties": pen, "false_penalty_rate": pen / n3 if n3 else None,
               "clopper_pearson_upper_95": C.clopper_pearson_upper(pen, n3),
               "penalized_ranks": penalized,
               "sensitivity_c2": {"n_jobs_counted": n2, "false_penalties": pen2,
                                  "clopper_pearson_upper_95": C.clopper_pearson_upper(pen2, n2)},
               "image_check": {"tau_img": table["tau_img"], "n_jobs_counted": n_img, "jobs_exceeding": pen_img,
                               "rate": pen_img / n_img if n_img else None},
               "per_direction": per_dir, "noise_floor_same_machine": table["noise_floor_same_machine"],
               "note": "runner summary; W4 owns the final analysis"}
        C.write_json(os.path.join(self.dir, "report.json"), rep, indent=1)
        with open(os.path.join(self.dir, "E3_REPORT.md"), "w", encoding="utf-8") as f:
            f.write(report_md(rep, table))
        self.log.info("report", jobs_complete=jobs_complete, jobs_counted=n3, partial=len(partial),
                      false_penalties=pen, cp_upper=rep["clopper_pearson_upper_95"])
        return rep

    def status(self) -> dict:
        out = {}
        for split in SPLITS:
            jobs = self.jobs(split)
            for m in ("A", "B"):
                out[f"{split}/traj/{m}"] = sum(C.trajectory_done(self.traj_dir(split, m, r)) for r, _ in jobs)
                out[f"{split}/failed/{m}"] = sum(os.path.exists(self.fail_path(split, m, r)) for r, _ in jobs)
            for v in ("A", "B"):
                for p in ("A", "B"):
                    if split == "test" and v == p:
                        continue
                    out[f"{split}/{v}_verifies_{p}"] = sum(os.path.exists(self.unit_path(split, v, p, r))
                                                           for r, _ in jobs)
            out[f"{split}/expected"] = len(jobs)
        out["tau_frozen"] = os.path.exists(tau_paths(self.root)[0])
        for k, v in out.items():
            print(f"{k:28s} {v}")
        return out


def _g(v, spec=".3e"):
    return "—" if v is None else format(v, spec)


def report_md(rep: dict, table: dict) -> str:
    L = ["# E3 主档认证：运行器汇总（自动生成；最终分析以 W4 为准）", "",
         f"- 容差表 SHA-256：`{rep['tau_table_sha256']}`；模式：{rep['mode']}",
         f"- 测试作业：{rep['n_jobs_complete']} / {rep['n_test_jobs']} 个两个方向都复算完成；计入 n 的 "
         f"{rep['n_jobs_counted']} 个（PREREG 4.3：缺一个方向的作业只在已出现误罚时计入）；部分缺失 "
         f"{len(rep['partial_jobs'])} 个：{[p['rank'] for p in rep['partial_jobs']] or '无'}",
         f"- **误罚（c = 3）：{rep['false_penalties']} 个作业；误罚率 {_g(rep['false_penalty_rate'], '.4f')}；"
         f"Clopper–Pearson 单侧 95% 上界 {_g(rep['clopper_pearson_upper_95'], '.4f')}**",
         f"- 敏感性口径（c = 2，只报告）：误罚 {rep['sensitivity_c2']['false_penalties']} 个，上界 "
         f"{_g(rep['sensitivity_c2']['clopper_pearson_upper_95'], '.4f')}",
         f"- 图像检查：τ_img = {_g(rep['image_check']['tau_img'], '.3f')}（8×8 块平均差，0–255 级），超限作业 "
         f"{rep['image_check']['jobs_exceeding']} 个", "",
         "| 方向（生成→复算） | 单元 | 正常 | 超限轨迹（c=3） | 超限轨迹（c=2） | 最大 rel_eps | 最大 rel_eps/τ_s | 最大块误差 |",
         "|---|---|---|---|---|---|---|---|"]
    for d, s in rep["per_direction"].items():
        L.append(f"| {d} | {s['n_units']} | {s['n_ok']} | {s['n_traj_exceed']} | {s['n_traj_exceed_c2']} | "
                 f"{_g(s['max_rel_eps'])} | {_g(s['max_ratio_to_tau'], '.3f')} | {_g(s['max_local_max'], '.2f')} |")
    L += ["", "| 步 | M_s | τ_s（c=3） | A→B 超限 | B→A 超限 |", "|---|---|---|---|---|"]
    for s in range(table["num_steps"]):
        L.append(f"| {s + 1} | {_g(table['M_s'][s])} | {_g(table['tau'][s])} | "
                 f"{rep['per_direction']['A->B']['exceed_per_step'][s]} | {rep['per_direction']['B->A']['exceed_per_step'][s]} |")
    return "\n".join(L) + "\n"


def plan(machine: str, n_calib: int = 40, n_test: int = 300, T: int = 30) -> list[dict]:
    """CFG-call counts per stage on one machine (smoke projection; docs/RUNNERS.md)."""
    return [{"stage": "e3_calib_produce", "model": KEY, "calls": {"R": n_calib * T}, "decodes": n_calib,
             "decode_kind": "runner", "loads": 1},
            {"stage": "e3_calib_verify", "model": KEY, "calls": {"verify": 2 * n_calib * T}, "decodes": n_calib,
             "decode_kind": "runner", "loads": 1},
            {"stage": "e3_test_produce", "model": KEY, "calls": {"R": n_test * T}, "decodes": n_test,
             "decode_kind": "runner", "loads": 1},
            {"stage": "e3_test_verify", "model": KEY, "calls": {"verify": n_test * T}, "decodes": n_test,
             "decode_kind": "runner", "loads": 1}]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["calib-produce", "calib-verify", "freeze-tau", "test-produce", "test-verify",
                                      "report", "status"])
    ap.add_argument("--machine", choices=["A", "B"], default="A")
    ap.add_argument("--root", required=True, help="results root on the share, e.g. /root/autodl-fs/vgen/results")
    ap.add_argument("--limit", type=int, default=None, help="first N jobs of each range (rehearsals only)")
    ap.add_argument("--dry", action="store_true", help="CPU rehearsal with the local SD1.5 (128 px, T=4)")
    ap.add_argument("--retry-failed", action="store_true", help="retry jobs recorded as OOM (labelled re-run)")
    ap.add_argument("--allow-incomplete", action="store_true", help="freeze-tau: accept missing calibration units")
    ap.add_argument("--same-machine", action="store_true", help="test-verify: also run the same-machine check")
    a = ap.parse_args(argv)

    def go():
        cert = Cert(a.root, a.machine, "dry" if a.dry else "real", a.limit, phase=a.phase,
                    need_gpu=a.phase not in ("freeze-tau", "report", "status"))
        if a.phase == "calib-produce":
            cert.produce("calib", a.retry_failed)
        elif a.phase == "calib-verify":
            cert.verify("calib")
        elif a.phase == "freeze-tau":
            cert.freeze_tau(a.allow_incomplete)
        elif a.phase == "test-produce":
            cert.produce("test", a.retry_failed)
        elif a.phase == "test-verify":
            cert.verify("test", same_machine=a.same_machine or None)
        elif a.phase == "report":
            cert.report()
        else:
            cert.status()

    return C.run_cli(go)


if __name__ == "__main__":
    sys.exit(main())

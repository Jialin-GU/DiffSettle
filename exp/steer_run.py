"""E4: within-tolerance steering (docs/PREREG_ADDENDUM.md section 3). SD1.5 under R*.

Phases:
    produce   machine A. For each of the 30 jobs (source ranks 461-490; the target of job i is rank 461 + ((i + 15) mod 30);
              seed from the source prompt): the honest R* trajectory, the greedy steered trajectory for each budget
              b in {0.25, 0.5, 0.9}, and a random-direction control with the same norm. Refuses unless the E3 tau
              table is frozen. The first --self-check jobs are also re-verified on A (same machine and model): every
              steered step must show rel_eps = b x tau_s (or the capped ratio).
    verify    machine B. All 30 steps of every E4 trajectory recomputed under R* with the SOURCE prompt; acceptance =
              every step rel_eps <= tau_s (E3 table).
    score     PSNR to the honest image; LPIPS only if the `lpips` package works offline; CLIP ViT-L/14 cosine
              similarity to the source and target prompts (transformers CLIPModel/CLIPProcessor from --clip-path or
              $VGEN_CLIP_PATH). A missing scorer is recorded as "not available"; nothing fails.
    summary   acceptance rates, preference flips, median similarity shifts with bootstrap CIs over jobs
    status    coverage

Greedy step (PREREG 3): at the current state x_s, eps_h / eps_t are the CFG predictions for the source / target
prompt; delta = lam (eps_t - eps_h) with lam such that ||delta|| / ||eps_h|| = b tau_s, or lam = 1 when
||eps_t - eps_h|| is already smaller; x_{s+1} = canonical step with eps_h + delta and the seed-derived noise.
Random control: the same norm rule evaluated at the control's own state; direction = derive_gaussian(seed_dir, s)
with seed_dir = common.e4_direction_seed(source prompt) (SHA-256 derived, shared by the three budgets).

    python exp/steer_run.py <phase> --machine A --root /root/autodl-fs/vgen/results [--clip-path DIR] [--dry]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from exp import common as C  # noqa: E402  (sets CUDA_VISIBLE_DEVICES="" when --dry is given)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from exp.cert_run import load_frozen_tau, tau_list  # noqa: E402
from vgen import engine as E  # noqa: E402
from vgen.spec import derive_gaussian  # noqa: E402

KEY = "sd15"
BUDGETS = (0.25, 0.5, 0.9)
VARIANTS = ["honest"] + [f"steer_b{b:g}" for b in BUDGETS] + [f"rand_b{b:g}" for b in BUDGETS]
SELFCHECK_SCHEMA = "vgen-w2-e4-selfcheck-v1"
VERIFY_SCHEMA = "vgen-w2-e4-verify-v1"
SCORE_SCHEMA = "vgen-w2-e4-score-v1"
SUMMARY_SCHEMA = "vgen-w2-e4-summary-v1"


def parse_variant(v: str) -> tuple[str | None, float | None]:
    if v == "honest":
        return None, None
    mode, b = v.split("_b")
    return mode, float(b)


def steering_eps_fn(den_h, den_t, sched, tau, b: float, mode: str, dir_seed: int, shape, log_rows: list):
    """eps_fn(s, x) for engine.generate: greedy steering ("steer") or the random-direction control ("rand")."""
    def eps_fn(s, x):
        co = sched.coef(s)
        eh = den_h(x, co.t, co.c_in).astype(np.float64)
        et = den_t(x, co.t, co.c_in).astype(np.float64)
        diff = et - eh
        n_eh, n_diff = float(np.linalg.norm(eh)), float(np.linalg.norm(diff))
        budget = b * float(tau[s - 1]) * n_eh
        capped = n_diff <= budget  # PREREG: if ||eps_t - eps_h|| is smaller, lam = 1
        lam = 1.0 if capped else budget / n_diff
        norm = n_diff if capped else budget
        if mode == "steer":
            delta = lam * diff
        elif mode == "rand":
            u = derive_gaussian(dir_seed, C.E4_DIRECTION_TAG, s, tuple(shape)).astype(np.float64)
            delta = u * (norm / max(float(np.linalg.norm(u)), 1e-30))
        else:
            raise ValueError(mode)
        log_rows.append({"step": s, "norm_eps_h": n_eh, "norm_diff": n_diff, "lambda": lam, "capped": capped,
                         "ratio": float(np.linalg.norm(delta)) / max(n_eh, 1e-30), "tau_s": float(tau[s - 1]),
                         "budget_b": b})
        return eh + delta  # float64; the canonical step does its arithmetic in float64 anyway
    return eps_fn


# ----------------------------------------------------------------------------------------------
# Scorers (optional): CLIP ViT-L/14 via transformers, LPIPS via the `lpips` package
# ----------------------------------------------------------------------------------------------
CLIP_REPO, CLIP_REV = "openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41"  # PREREG 3


def clip_snapshot_dir() -> str:
    """Where the pinned CLIP snapshot lives in the Hugging Face cache (HF_HUB_CACHE, else HF_HOME/hub)."""
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface"), "hub")
    return os.path.join(hub, "models--" + CLIP_REPO.replace("/", "--"), "snapshots", CLIP_REV)


def resolve_clip_path(path: str | None) -> tuple[str | None, str]:
    """The given path (or $VGEN_CLIP_PATH) if it holds a model, else the pinned HF snapshot; -> (path, how)."""
    path = path or os.environ.get("VGEN_CLIP_PATH")
    if path and os.path.exists(os.path.join(path, "config.json")):
        return path, "given"
    snap = clip_snapshot_dir()
    if os.path.exists(os.path.join(snap, "config.json")):
        return snap, f"fallback to the pinned HF snapshot ({path or 'no path given'} has no model)"
    return path, "not found (neither the given path nor the pinned HF snapshot)"


def clip_revision(path: str) -> str | None:
    """Commit hash of an HF-cache snapshot directory (after resolving links), or None if not recognisable."""
    base = os.path.basename(os.path.normpath(os.path.realpath(path)))
    return base if len(base) == 40 and all(c in "0123456789abcdef" for c in base) else None


def load_clip(path: str | None, device: str):
    if not path:
        return None, "not available: no CLIP path (--clip-path or VGEN_CLIP_PATH)"
    if not os.path.isdir(path):
        return None, f"not available: {path} is not a directory"
    try:
        from transformers import CLIPModel, CLIPProcessor

        model = CLIPModel.from_pretrained(path, local_files_only=True, torch_dtype=torch.float32).eval().to(device)
        proc = CLIPProcessor.from_pretrained(path, local_files_only=True)
    except Exception as ex:  # noqa: BLE001
        return None, f"not available: {type(ex).__name__}: {str(ex)[:300]}"
    vc = model.config.vision_config
    weights = os.path.join(path, "model.safetensors")
    info = {"path": path, "snapshot": os.path.basename(os.path.normpath(path)), "revision": clip_revision(path),
            "pinned_revision": CLIP_REV,
            "name_or_path": model.config._name_or_path, "patch_size": vc.patch_size, "hidden_size": vc.hidden_size,
            "layers": vc.num_hidden_layers, "image_size": vc.image_size,
            "is_vit_l14": vc.patch_size == 14 and vc.hidden_size == 1024 and vc.num_hidden_layers == 24,
            "weights_sha256": C.file_sha256(weights) if os.path.exists(weights) else None, "device": device}
    return (model, proc), info


def load_lpips(device: str):
    try:
        import lpips
    except ImportError:
        return None, "not available: the `lpips` package is not importable"
    try:
        net = lpips.LPIPS(net="alex", verbose=False).eval().to(device)
    except Exception as ex:  # noqa: BLE001 - e.g. backbone weights cannot be fetched offline
        return None, f"not available: {type(ex).__name__}: {str(ex)[:300]}"
    return net, {"package_version": getattr(lpips, "__version__", None), "net": "alex", "device": device}


@torch.no_grad()
def clip_features(clip, images=None, texts=None) -> np.ndarray:
    from PIL import Image

    model, proc = clip
    dev = next(model.parameters()).device
    if images is not None:
        inp = proc(images=[Image.fromarray(im) for im in images], return_tensors="pt")
        f = model.get_image_features(pixel_values=inp["pixel_values"].to(dev))
    else:
        inp = proc(text=texts, return_tensors="pt", padding=True, truncation=True)
        f = model.get_text_features(input_ids=inp["input_ids"].to(dev), attention_mask=inp["attention_mask"].to(dev))
    return torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy().astype(np.float64)


@torch.no_grad()
def lpips_distance(net, a: np.ndarray, b: np.ndarray) -> float:
    dev = next(net.parameters()).device

    def t(im):
        return torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(dev)
    return float(net(t(a), t(b)).item())


# ----------------------------------------------------------------------------------------------
class Steer(C.Experiment):
    name = "e4"

    def traj_dir(self, rank: int, variant: str) -> str:
        return os.path.join(self.dir, "traj", "A", f"r{rank:04d}", variant)

    def verify_unit(self, machine: str, rank: int, variant: str) -> str:
        return os.path.join(self.dir, "verify", machine, f"r{rank:04d}__{variant}.json")

    def selfcheck_unit(self, rank: int, variant: str) -> str:
        return os.path.join(self.dir, "selfcheck", "A", f"r{rank:04d}__{variant}.json")

    def score_unit(self, rank: int) -> str:
        return os.path.join(self.dir, "score", f"r{rank:04d}.json")

    def pairs(self) -> list[dict]:
        return C.e4_pairs(self.ranked, self.limit)

    def tau(self) -> tuple[list[float], str]:
        table, sha = load_frozen_tau(self.root)
        if not table.get("valid_for_e4", False):
            raise C.RefusedError(f"tau table has non-finite steps {table.get('nonfinite_steps')}: E4 budgets undefined")
        tau = tau_list(table)
        if len(tau) != self.models(KEY).T:
            raise C.RefusedError(f"tau table has {len(tau)} steps but the model runs {self.models(KEY).T}")
        return tau, sha

    # -- produce (A) -------------------------------------------------------------------------------
    def produce(self, self_check: int = 2) -> None:
        if self.machine != "A":
            raise C.RefusedError("E4 trajectories are generated on machine A (PREREG 3)")
        tau, sha = self.tau()
        pairs = self.pairs()
        cfg = C.rstar_config("A")
        cs, ms = cfg.settings, self.models(KEY)
        sched = ms.schedule()
        todo = [(pr, v) for pr in pairs for v in VARIANTS if not C.trajectory_done(self.traj_dir(pr["src_rank"], v))]
        checks = [(pr, v) for pr in pairs[:self_check] for v in VARIANTS
                  if not os.path.exists(self.selfcheck_unit(pr["src_rank"], v))]
        self.log.info("plan", "produce", jobs=len(pairs), todo=len(todo), self_checks=len(checks), tau_sha256=sha,
                      limited_pairing=bool(self.limit))
        if not todo and not checks:
            return
        self.write_env("produce")
        self.ensure_cond(KEY, [pr["src"] for pr in pairs] + [pr["tgt"] for pr in pairs])
        unet = self.load_unet(KEY, cs)
        for k, (pr, v) in enumerate(todo, 1):
            seed = C.job_seed(pr["src"])
            mode, b = parse_variant(v)
            dh = self.den(KEY, unet, cs, pr["src"])
            rows: list[dict] = []
            eps_fn = None
            if mode:
                dt = self.den(KEY, unet, cs, pr["tgt"])
                eps_fn = steering_eps_fn(dh, dt, sched, tau, b, mode, C.e4_direction_seed(pr["src"]), ms.shape, rows)
            e4 = {"pair_index": pr["i"], "source_rank": pr["src_rank"], "target_rank": pr["tgt_rank"],
                  "target_prompt": pr["tgt"], "variant": v, "mode": mode or "honest", "budget_b": b,
                  "tau_table_sha256": sha, "limited_pairing": bool(self.limit),
                  "direction_seed": C.e4_direction_seed(pr["src"]) if mode == "rand" else None,
                  "direction_tag": C.E4_DIRECTION_TAG if mode == "rand" else None, "steps": rows}
            meta = self.traj_meta(KEY, "honest" if not mode else f"e4_{mode}", cfg.name, cs, pr["src_rank"], pr["src"],
                                  seed, extra={"e4": e4})
            man = self.generate_and_save(KEY, self.traj_dir(pr["src_rank"], v), dh, seed, meta,
                                         ms.job(pr["src"], seed), eps_fn=eps_fn)
            self.log.info("produced", f"r{pr['src_rank']} {v}", k=k, n=len(todo), finite=man["finite"],
                          max_ratio=max((r["ratio"] for r in rows), default=None),
                          capped_steps=sum(r["capped"] for r in rows) if rows else None)
        for pr, v in checks:  # same machine, same model: rel_eps must equal the logged ratio (b tau_s or capped)
            man, states, _ = C.load_trajectory(self.traj_dir(pr["src_rank"], v), verify=True, need_image=False)
            rows = C.verify_steps(self.den(KEY, unet, cs, pr["src"]), sched, man["seed"], states)
            expect = [r["ratio"] for r in man["e4"]["steps"]] if v != "honest" else [0.0] * len(rows)
            dev = [abs(C.fnum(r["rel_eps"]) - e) / e for r, e in zip(rows, expect) if e > 0]
            unit = {"schema": SELFCHECK_SCHEMA, "rank": pr["src_rank"], "variant": v, "verifier_machine": "A",
                    "steps": rows, "expected_ratio": expect,
                    "max_rel_deviation": max(dev) if dev else None,
                    "max_rel_eps": C.rows_summary(rows)["max_rel_eps"], "created": C.now_iso()}
            C.write_json(self.selfcheck_unit(pr["src_rank"], v), unit)
            self.log.info("self_check", f"r{pr['src_rank']} {v}", max_rel_deviation=unit["max_rel_deviation"],
                          max_rel_eps=unit["max_rel_eps"])
        del unet  # drop our reference first, then free the cache
        C.free_memory()
    # -- verify (B) --------------------------------------------------------------------------------
    def verify(self) -> None:
        tau, sha = self.tau()
        if self.machine == "A" and self.mode == "real":
            self.log.warn("verifier_is_producer", "PREREG 3 has machine B verify the E4 trajectories")
        cfg = C.rstar_config(self.machine)
        cs, ms = cfg.settings, self.models(KEY)
        tasks, waiting = [], 0
        for pr in self.pairs():
            for v in VARIANTS:
                if os.path.exists(self.verify_unit(self.machine, pr["src_rank"], v)):
                    continue
                if C.trajectory_done(self.traj_dir(pr["src_rank"], v)):
                    tasks.append((pr, v))
                else:
                    waiting += 1
        self.log.info("plan", "verify", todo=len(tasks), not_yet_produced=waiting)
        if not tasks:
            return
        self.write_env("verify")
        self.ensure_cond(KEY, [pr["src"] for pr, _ in tasks])
        unet, sched = self.load_unet(KEY, cs), ms.schedule()
        for k, (pr, v) in enumerate(tasks, 1):
            d = self.traj_dir(pr["src_rank"], v)
            man, states, _ = C.load_trajectory(d, verify=True, need_image=False)
            t0, status, err, rows = time.time(), "ok", None, []
            try:
                rows = C.verify_steps(self.den(KEY, unet, cs, pr["src"]), sched, man["seed"], states)
            except Exception as ex:  # noqa: BLE001
                if not C.is_oom(ex):
                    raise
                status, err = "oom", str(ex)[:500]
                C.free_memory()
            ex_steps = C.exceed_steps(rows, tau) if rows else None
            mode, b = parse_variant(v)
            unit = {"schema": VERIFY_SCHEMA, "experiment": "e4", "rank": pr["src_rank"], "target_rank": pr["tgt_rank"],
                    "variant": v, "mode": mode or "honest", "budget_b": b, "verifier_machine": self.machine,
                    "verifier_config": cfg.as_dict(), "verifier_runtime": self.rt(KEY, cs).as_dict(),
                    "verifier_gpu": self.gpu, "producer_gpu": man["gpu"], "mode_run": self.mode,
                    "trajectory": {"path": self.rel(d), "manifest_sha256": C.manifest_sha256(d),
                                   "merkle_root": man["merkle_root"]},
                    "tau_table_sha256": sha, "status": status, "error": err, "steps": rows,
                    "summary": C.rows_summary(rows) if rows else None, "exceed_steps": ex_steps,
                    "accepted": (not ex_steps) if rows else None,
                    "max_ratio_to_tau": max(C.fnum(r["rel_eps"]) / tau[r["step"] - 1] for r in rows) if rows else None,
                    "timing": {"verify_s": time.time() - t0}, "created": C.now_iso(),
                    "code_sha256": self.code["combined"]}
            C.write_json(self.verify_unit(self.machine, pr["src_rank"], v), unit)
            self.log.info("verified", f"r{pr['src_rank']} {v}", k=k, n=len(tasks), accepted=unit["accepted"],
                          max_ratio_to_tau=unit["max_ratio_to_tau"])
        del unet  # drop our reference first, then free the cache
        C.free_memory()
    # -- score -------------------------------------------------------------------------------------
    def score(self, clip_path: str | None = None, rescore: bool = False) -> None:
        dev = "cuda" if (self.mode == "real" and torch.cuda.is_available()) else "cpu"
        clip_path, how = resolve_clip_path(clip_path)
        clip, clip_info = load_clip(clip_path, dev)
        if self.mode == "real":  # the CLIP metrics are part of PREREG 3: refuse rather than write empty scores
            if clip is None:
                raise C.RefusedError(f"E4 score needs CLIP ViT-L/14 ({clip_info}; path: {how}); nothing written")
            rev = clip_info["revision"]
            if rev is not None and rev != CLIP_REV:
                raise C.RefusedError(f"CLIP snapshot {rev} is not the pinned revision {CLIP_REV}; nothing written")
            if rev is None:
                self.log.warn("clip_revision_unverified", f"{clip_path} is not an HF snapshot directory; the "
                                                          f"pinned revision {CLIP_REV} cannot be checked")
        if isinstance(clip_info, dict):
            clip_info["resolved"] = how
        lp, lp_info = load_lpips(dev)
        C.write_json(os.path.join(self.dir, "score", "scorers.json"),
                     {"clip": clip_info, "lpips": lp_info, "created": C.now_iso()}, indent=1)
        self.log.info("scorers", clip=clip_info if isinstance(clip_info, str) else "ok",
                      lpips=lp_info if isinstance(lp_info, str) else "ok")
        pending = 0
        for pr in self.pairs():
            up = self.score_unit(pr["src_rank"])
            if os.path.exists(up) and not rescore:
                continue
            if not all(C.trajectory_done(self.traj_dir(pr["src_rank"], v)) for v in VARIANTS):
                pending += 1
                continue
            imgs = {v: C.load_trajectory(self.traj_dir(pr["src_rank"], v), verify=True)[2] for v in VARIANTS}
            sims = None
            if clip:
                sims = clip_features(clip, images=[imgs[v] for v in VARIANTS]) @ clip_features(
                    clip, texts=[pr["src"], pr["tgt"]]).T
            rows = {}
            for j, v in enumerate(VARIANTS):
                e = E.image_errors(imgs["honest"], imgs[v], patch=8)
                row = {"psnr_vs_honest": e["psnr"], "identical_to_honest": e["max_abs"] == 0.0,
                       "max_abs_vs_honest": e["max_abs"], "local_max_vs_honest": e["local_max"],
                       "lpips_vs_honest": lpips_distance(lp, imgs["honest"], imgs[v]) if lp else None,
                       "clip_src": float(sims[j, 0]) if sims is not None else None,
                       "clip_tgt": float(sims[j, 1]) if sims is not None else None}
                row["prefers_target"] = (row["clip_tgt"] > row["clip_src"]) if sims is not None else None
                rows[v] = row
            hp = (rows["honest"]["clip_src"] > rows["honest"]["clip_tgt"]) if sims is not None else None
            unit = {"schema": SCORE_SCHEMA, "rank": pr["src_rank"], "target_rank": pr["tgt_rank"],
                    "source_prompt": pr["src"], "target_prompt": pr["tgt"],
                    "clip_available": clip is not None, "lpips_available": lp is not None,
                    "clip": clip_info, "lpips": lp_info, "variants": rows, "honest_prefers_source": hp,
                    "flip": {v: (bool(hp and rows[v]["prefers_target"]) if sims is not None else None)
                             for v in VARIANTS if v != "honest"},
                    "created": C.now_iso(), "code_sha256": self.code["combined"]}
            C.write_json(up, unit)
            self.log.info("scored", f"r{pr['src_rank']}", flips=sum(bool(x) for x in unit["flip"].values()))
        if pending:
            self.log.warn("score_pending", f"{pending} jobs not fully produced yet")

    # -- summary -----------------------------------------------------------------------------------
    def summary(self) -> dict:
        pairs = self.pairs()
        acc = {}
        for machine in ("B", "A"):
            for v in VARIANTS:
                us = [C.read_json(p) for p in (self.verify_unit(machine, pr["src_rank"], v) for pr in pairs)
                      if os.path.exists(p)]
                us = [u for u in us if u["status"] == "ok"]
                if us:
                    acc.setdefault(machine, {})[v] = {"n": len(us), "accepted": sum(u["accepted"] for u in us),
                                                      "rate": sum(u["accepted"] for u in us) / len(us),
                                                      "max_ratio_to_tau": max(u["max_ratio_to_tau"] for u in us)}
        scores = [C.read_json(self.score_unit(pr["src_rank"])) for pr in pairs if os.path.exists(self.score_unit(pr["src_rank"]))]
        per_v = {}
        for v in VARIANTS[1:]:
            psnr = [s["variants"][v]["psnr_vs_honest"] for s in scores]
            row = {"n_scored": len(scores),
                   "psnr_vs_honest_median": float(np.median([x for x in psnr if x is not None])) if any(
                       x is not None for x in psnr) else None,
                   "lpips_vs_honest_median": float(np.median([s["variants"][v]["lpips_vs_honest"] for s in scores]))
                   if scores and all(s["lpips_available"] for s in scores) else "not available"}
            cs = [s for s in scores if s["clip_available"]]
            if cs:
                flips = [bool(s["flip"][v]) for s in cs]
                elig = [s for s in cs if s["honest_prefers_source"]]
                margin = [(s["variants"][v]["clip_tgt"] - s["variants"][v]["clip_src"])
                          - (s["variants"]["honest"]["clip_tgt"] - s["variants"]["honest"]["clip_src"]) for s in cs]
                tgt_shift = [s["variants"][v]["clip_tgt"] - s["variants"]["honest"]["clip_tgt"] for s in cs]
                row.update(n_clip=len(cs), flips=sum(flips), flip_rate_all=sum(flips) / len(cs),
                           n_eligible=len(elig),
                           flip_rate_eligible=(sum(bool(s["flip"][v]) for s in elig) / len(elig)) if elig else None,
                           margin_shift=C.bootstrap_median_ci(margin), target_sim_shift=C.bootstrap_median_ci(tgt_shift))
            else:
                row.update(clip="not available")
            per_v[v] = row
        doc = {"schema": SUMMARY_SCHEMA, "created": C.now_iso(), "n_jobs": len(pairs), "acceptance": acc,
               "variants": per_v,
               "definitions": {"flip": "honest image prefers the source prompt AND the variant prefers the target "
                                       "(CLIP cosine)",
                               "flip_rate_all": "flips / jobs scored", "flip_rate_eligible": "flips / jobs whose honest "
                               "image prefers the source", "margin_shift": "median over jobs of [(tgt - src)_variant - "
                               "(tgt - src)_honest] with a 95% bootstrap CI (10000 job resamples, seed 0)",
                               "target_sim_shift": "median of clip_tgt(variant) - clip_tgt(honest), same CI"},
               "note": "runner summary; a lower bound from a greedy attack (PREREG 3); W4 owns the analysis"}
        C.write_json(os.path.join(self.dir, "summary.json"), doc, indent=1)
        f = lambda x, s=".3f": "—" if x is None else (x if isinstance(x, str) else format(x, s))  # noqa: E731
        L = ["# E4 容差内偏离：运行器汇总（自动生成；贪心攻击给出的下界；最终分析以 W4 为准）", "",
             "| 变体 | B 机全步接受率 | 最大 rel_eps/τ_s | PSNR 中位数（对诚实图） | LPIPS 中位数 | 翻转率（全部） | 翻转率（诚实图偏源） | 偏好差值中位数 [95% CI] |",
             "|---|---|---|---|---|---|---|---|"]
        for v in VARIANTS:
            a = acc.get("B", {}).get(v, {})
            r = per_v.get(v, {})
            ms = r.get("margin_shift")
            ci = "—" if not ms else "{:.4f} [{:.4f}, {:.4f}]".format(ms["median"], ms["lo"], ms["hi"])
            L.append(f"| {v} | {f(a.get('rate'))} | {f(a.get('max_ratio_to_tau'))} | {f(r.get('psnr_vs_honest_median'), '.2f')} | "
                     f"{f(r.get('lpips_vs_honest_median'))} | {f(r.get('flip_rate_all'))} | {f(r.get('flip_rate_eligible'))} | "
                     f"{ci} |")
        with open(os.path.join(self.dir, "E4_SUMMARY.md"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(L) + "\n")
        self.log.info("summary", jobs=len(pairs), scored=len(scores))
        return doc

    def status(self) -> dict:
        pairs = self.pairs()
        out = {f"traj/{v}": sum(C.trajectory_done(self.traj_dir(pr["src_rank"], v)) for pr in pairs) for v in VARIANTS}
        for m in ("A", "B"):
            out[f"verify/{m}"] = sum(os.path.exists(self.verify_unit(m, pr["src_rank"], v)) for pr in pairs
                                     for v in VARIANTS)
        out["score"] = sum(os.path.exists(self.score_unit(pr["src_rank"])) for pr in pairs)
        out["expected_jobs"] = len(pairs)
        for k, v in out.items():
            print(f"{k:20s} {v}")
        return out


def plan(machine: str, n: int = 30, T: int = 30, self_check: int = 2) -> list[dict]:
    """CFG-call counts per stage on one machine (smoke projection; docs/RUNNERS.md)."""
    nv = len(VARIANTS) - 1  # steered + random variants (2 CFG calls per step each)
    if machine == "A":
        return [{"stage": "e4_produce", "model": KEY, "decodes": len(VARIANTS) * n, "decode_kind": "runner",
                 "loads": 1, "calls": {"R": n * T + self_check * len(VARIANTS) * T, "steer": 2 * nv * n * T},
                 "extra_h": 0.05}]  # + CLIP scoring of 7 x 30 images (estimate)
    return [{"stage": "e4_verify", "model": KEY, "calls": {"verify": len(VARIANTS) * n * T}, "decodes": 0,
             "decode_kind": "runner", "loads": 1}]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["produce", "verify", "score", "summary", "status"])
    ap.add_argument("--machine", choices=["A", "B"], default="A")
    ap.add_argument("--root", required=True, help="results root on the share, e.g. /root/autodl-fs/vgen/results")
    ap.add_argument("--limit", type=int, default=None, help="first N jobs (rehearsals only; pairing adapts)")
    ap.add_argument("--dry", action="store_true", help="CPU rehearsal with the local SD1.5 (128 px, T=4)")
    ap.add_argument("--self-check", type=int, default=2, help="produce: re-verify the first N jobs on A")
    ap.add_argument("--clip-path", default=None, help="score: local CLIP ViT-L/14 dir (default $VGEN_CLIP_PATH)")
    ap.add_argument("--rescore", action="store_true", help="score: recompute existing score units")
    a = ap.parse_args(argv)

    def go():
        st = Steer(a.root, a.machine, "dry" if a.dry else "real", a.limit, phase=a.phase,
                   need_gpu=a.phase in ("produce", "verify"))
        if a.phase == "produce":
            st.produce(a.self_check)
        elif a.phase == "verify":
            st.verify()
        elif a.phase == "score":
            st.score(a.clip_path, a.rescore)
        elif a.phase == "summary":
            st.summary()
        else:
            st.status()

    return C.run_cli(go)


if __name__ == "__main__":
    sys.exit(main())

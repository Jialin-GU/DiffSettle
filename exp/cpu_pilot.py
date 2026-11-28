"""CPU pilot (NOT the gate): SD1.5 at small resolution, few steps, CPU only.

Early, clearly-labelled signal on
  - single-step errors under benign compute variations available on CPU,
  - single-step errors of cheating provers (proxies that need no download),
  - whether full re-generation drifts while single steps do not,
  - the VAE local-error check, and
  - how far a prover can steer the output while every step stays within a tolerance.

Politeness: other sessions run GPU jobs on this machine and the IGF session's ComfyUI needs most of the RAM.
Before every unit of work (one prompt) the pilot checks the shared GPU lock; while IGF holds it, all model
weights are dropped from memory and rebuilt afterwards (models live in rebuildable `Slot`s).

usage: python exp/cpu_pilot.py --out results/pilot/run1 [--phase all|ref|benign|...] [--prompts 4 --steps 16 --res 256]
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import dataclasses
import gc
import hashlib
import json
import os
import platform
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the local GPU belongs to other projects
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from vgen import engine as E  # noqa: E402
from vgen import models as Mo  # noqa: E402
from vgen.spec import image_digest, latent_digest  # noqa: E402

PROMPTS = [
    "a red fox sitting in fresh snow, golden hour photograph",
    "an isometric illustration of a tiny lighthouse on a rocky island",
    "a bowl of ramen with a soft-boiled egg, studio lighting",
    "portrait of an elderly fisherman with a weathered face, film grain",
    "a futuristic city skyline at night with neon reflections on wet streets",
    "a watercolor painting of sunflowers in a blue vase",
]
R = E.ComputeSettings(dtype="float32", attn="sdpa", cfg_batched=True, batch_pad=0, threads=8)
BENIGN = {
    "attn_classic": dataclasses.replace(R, attn="classic"),
    "attn_sdpa_math": dataclasses.replace(R, attn="sdpa_math"),
    "cfg_split": dataclasses.replace(R, cfg_batched=False),
    "batch4": dataclasses.replace(R, batch_pad=3),
    "threads4": dataclasses.replace(R, threads=4),
}
LOW_PRECISION = {"bf16": dataclasses.replace(R, dtype="bfloat16"), "fp16": dataclasses.replace(R, dtype="float16")}
LOW_PRECISION_PROMPTS = 2  # no native bf16/fp16 on this CPU: ~13 s per CFG step
WEIGHT_CHEATS = ["int8", "lora_0.001", "lora_0.01", "lora_0.1"]
PHASES = ["ref", "benign", "cheat_soft", "vae_steer", "cheat_weights", "lowprec"]
GPU_LOCK_OWNER = r"E:\gpu_coord\LOCK\owner.txt"


def seed_of(prompt: str) -> int:
    return int.from_bytes(hashlib.sha256(("VGEN-pilot|" + prompt).encode()).digest()[:4], "big")


# ---------------------------------------------------------------------------------------------
# Politeness guard
# ---------------------------------------------------------------------------------------------
class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def phys_avail_gb() -> float:
    st = _MemStatus()
    st.dwLength = ctypes.sizeof(st)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return st.ullAvailPhys / 2**30


def igf_holds_gpu() -> bool:
    try:
        with open(GPU_LOCK_OWNER, encoding="utf-8") as f:
            return "session=IGF" in f.read()
    except OSError:
        return False


def polite_wait(log, need_phys=8.0, max_wait_min=24 * 60):
    t0, last = time.time(), 0.0
    while True:
        phys, igf = phys_avail_gb(), igf_holds_gpu()
        if phys >= need_phys and not igf:
            return
        if time.time() - t0 > max_wait_min * 60:
            raise SystemExit("guard: gave up waiting")
        if time.time() - last > 1800:  # log every 30 min while waiting
            log(f"guard: waiting (phys {phys:.1f} GB, need {need_phys}; IGF holds GPU lock: {igf})")
            last = time.time()
        time.sleep(60)


class Slot:
    """A model that can be dropped while other jobs need the RAM and rebuilt on demand."""

    def __init__(self, build):
        self.build, self.obj = build, None

    def get(self):
        if self.obj is None:
            self.obj = self.build()
        return self.obj

    def drop(self):
        self.obj = None


# ---------------------------------------------------------------------------------------------
class Pilot:
    def __init__(self, a):
        self.out = a.out
        os.makedirs(self.out, exist_ok=True)
        self.logf = open(os.path.join(self.out, "log.txt"), "a", encoding="utf-8")
        cfg_path = os.path.join(self.out, "config.json")
        if a.phase == "ref":
            self.cfg = {"prompts": PROMPTS[:a.prompts], "steps": a.steps, "res": a.res, "guidance": 7.5,
                        "sampler": "euler_a", "eta": 1.0, "reference_settings": R.as_dict()}
            self.cfg["seeds"] = [seed_of(p) for p in self.cfg["prompts"]]
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(self.cfg, f, indent=1, ensure_ascii=False)
        else:
            with open(cfg_path, encoding="utf-8") as f:
                self.cfg = json.load(f)
        self.prompts = self.cfg["prompts"]
        self.n, self.T, self.res, self.guidance = len(self.prompts), self.cfg["steps"], self.cfg["res"], self.cfg["guidance"]
        self.shape = (1, 4, self.res // 8, self.res // 8)
        self.sched = E.make_schedule(self.cfg["sampler"], self.T, eta=self.cfg["eta"])
        self.rows = {"steps": [], "full": [], "vae": [], "steer": []}
        self.hashes = {}
        self.slots: list[Slot] = []
        self.yields = 0

    def log(self, msg):
        line = f"{time.strftime('%F %T')} {msg}"
        print(line, flush=True)
        self.logf.write(line + "\n")
        self.logf.flush()

    # -- models ----------------------------------------------------------------------------------
    def slot(self, cs=R, transform=None, controlnet=False) -> Slot:
        def build():
            gc.collect()
            polite_wait(self.log)
            m = Mo.load_controlnet(Mo.SD15_CONTROLNET_CANNY) if controlnet else Mo.load_unet(Mo.SD15_DIR)
            if transform is not None:
                transform(m)  # weight transforms act on fresh fp32 weights
            return E.configure_unet(m, cs)
        s = Slot(build)
        self.slots.append(s)
        return s

    def release(self, *slots):
        for s in slots:
            s.drop()
            if s in self.slots:
                self.slots.remove(s)
        gc.collect()

    def yield_point(self):
        """Before each unit of work: while IGF holds the GPU lock (or RAM is short), drop every model and wait."""
        if igf_holds_gpu() or phys_avail_gb() < 4.0:
            self.yields += 1
            self.log("yield: IGF holds the GPU lock or RAM is short -> dropping models and waiting")
            for s in self.slots:
                s.drop()
            gc.collect()
            polite_wait(self.log)
            self.log("yield: resuming")

    # -- shared inputs -----------------------------------------------------------------------------
    def load_inputs(self, need_ref=True):
        texts = self.prompts + [""]
        path = os.path.join(self.out, "cond.npz")
        if not os.path.exists(path):
            enc = Mo.encode_sd15(texts)
            np.savez(path, **{f"c{i}": e["encoder_hidden_states"].numpy() for i, e in enumerate(enc)})
        z = np.load(path)
        self.cond = {t: {"encoder_hidden_states": torch.from_numpy(z[f"c{i}"])} for i, t in enumerate(texts)}
        self.vae = Mo.load_vae(Mo.SD15_DIR)
        if need_ref:
            from PIL import Image
            self.ref_states = [list(np.load(os.path.join(self.out, f"ref_states_p{i}.npy"))) for i in range(self.n)]
            self.ref_img = [np.asarray(Image.open(os.path.join(self.out, f"ref_img_p{i}.png")).convert("RGB"))
                            for i in range(self.n)]

    def den(self, unet, i, cs=R, text=None, guidance=None, **ctrl):
        c = self.cond[self.prompts[i] if text is None else text]
        return E.GuidedDenoiser(unet, c, self.cond[""], self.guidance if guidance is None else guidance, cs, **ctrl)

    def decode(self, latent):
        return Mo.decode(self.vae, latent, Mo.SD15_LATENT_SCALE)

    # -- measurements --------------------------------------------------------------------------
    def check_all_steps(self, den, i, states, kind, name):
        seed = seed_of(self.prompts[i])
        t0 = time.time()
        rows = [E.check_step(den, self.sched, seed, s, states[s - 1], states[s]) for s in range(1, self.T + 1)]
        self.rows["steps"] += [{"kind": kind, "setting": name, "prompt": i, **r} for r in rows]
        self.log(f"  {kind}/{name} p{i}: rel_eps max {max(r['rel_eps'] for r in rows):.3e} "
                 f"min {min(r['rel_eps'] for r in rows):.3e} ({time.time() - t0:.0f}s)")

    def full_compare(self, i, states, kind, name):
        img = self.decode(states[-1])
        e = E.image_errors(self.ref_img[i], img, patch=8)
        self.rows["full"].append({"kind": kind, "setting": name, "prompt": i,
                                  "rel_final_latent": E.rel_l2(self.ref_states[i][-1], states[-1]), **e})
        self.hashes[f"{kind}/{name}/p{i}/image"] = image_digest(img).hex()
        if i == 0:
            from PIL import Image
            Image.fromarray(img).save(os.path.join(self.out, f"img_{kind}_{name}_p0.png"))

    # -- phases ------------------------------------------------------------------------------
    def phase_ref(self):
        from PIL import Image

        self.load_inputs(need_ref=False)
        unet = self.slot(R)
        self.ref_states, self.ref_img = [], []
        for i in range(self.n):
            self.yield_point()
            t0 = time.time()
            st = E.generate(self.den(unet.get(), i), self.sched, seed_of(self.prompts[i]), self.shape)
            img = self.decode(st[-1])
            np.save(os.path.join(self.out, f"ref_states_p{i}.npy"), np.stack(st), allow_pickle=False)
            Image.fromarray(img).save(os.path.join(self.out, f"ref_img_p{i}.png"))
            self.ref_states.append(st)
            self.ref_img.append(img)
            self.hashes[f"ref/p{i}/states"] = [latent_digest(x).hex() for x in st]
            self.hashes[f"ref/p{i}/image"] = image_digest(img).hex()
            self.log(f"reference p{i}: {time.time() - t0:.0f}s")
        for i in range(self.n):  # sanity: identical settings must reproduce exactly (up to storage floor)
            self.yield_point()
            self.check_all_steps(self.den(unet.get(), i), i, self.ref_states[i], "benign", "same_settings")
        self.release(unet)

    def phase_benign(self):
        self.load_inputs()
        for name, cs in BENIGN.items():
            unet = self.slot(cs)
            for i in range(self.n):
                self.yield_point()
                d = self.den(unet.get(), i, cs)
                self.check_all_steps(d, i, self.ref_states[i], "benign", name)
                self.full_compare(i, E.generate(d, self.sched, seed_of(self.prompts[i]), self.shape), "benign", name)
            self.release(unet)

    def phase_cheat_soft(self):
        self.load_inputs()
        unet, ctrl = self.slot(R), self.slot(R, controlnet=True)
        cache = {}

        def lazy(den):
            def eps_fn(s, x):
                if s % 2 == 0 and "eps" in cache:
                    return cache["eps"]
                co = self.sched.coef(s)
                cache["eps"] = den(x, co.t, co.c_in)
                return cache["eps"]
            return eps_fn

        for name in ["skip_even", "prompt_swap", "cfg_half", "controlnet_1.0"]:
            for i in range(self.n):
                self.yield_point()
                seed = seed_of(self.prompts[i])
                if name == "skip_even":
                    cache.clear()
                    d = self.den(unet.get(), i)
                    st = E.generate(d, self.sched, seed, self.shape, eps_fn=lazy(d))
                elif name == "prompt_swap":
                    other = self.prompts[(i + 1) % self.n] if self.n > 1 else ""
                    st = E.generate(self.den(unet.get(), i, text=other), self.sched, seed, self.shape)
                elif name == "cfg_half":
                    st = E.generate(self.den(unet.get(), i, guidance=self.guidance / 2), self.sched, seed, self.shape)
                else:
                    st = E.generate(self.den(unet.get(), i, controlnet=ctrl.get(), control_image=self.control_image(),
                                             control_scale=float(name.split("_")[1])), self.sched, seed, self.shape)
                self.check_all_steps(self.den(unet.get(), i), i, st, "cheat", name)
                self.full_compare(i, st, "cheat", name)
        self.release(unet, ctrl)

    def phase_vae_steer(self):
        self.load_inputs()
        for i in range(self.n):
            lat = self.ref_states[i][-1]
            # (bf16 decode is left to the GPU gate run: without native bf16 this CPU needs minutes per image)
            torch.set_num_threads(4)
            img = self.decode(lat)
            torch.set_num_threads(R.threads)
            self.rows["vae"].append({"case": "threads4_decode", "prompt": i, **E.image_errors(self.ref_img[i], img, patch=8)})
            rng = np.random.default_rng(i)
            for size in (8, 16, 32):
                img = self.ref_img[i].copy()
                y = x = self.res // 2 - size // 2
                img[y:y + size, x:x + size] = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
                self.rows["vae"].append({"case": f"tamper_patch{size}", "prompt": i,
                                         **E.image_errors(self.ref_img[i], img, patch=8)})
            noisy = np.clip(self.ref_img[i].astype(np.int16) + rng.integers(-2, 3, self.ref_img[i].shape), 0, 255)
            self.rows["vae"].append({"case": "global_noise_pm2", "prompt": i,
                                     **E.image_errors(self.ref_img[i], noisy.astype(np.uint8), patch=8)})
        self.log("vae checks done")
        unet = self.slot(R)
        self.steering(unet)
        self.release(unet)

    def steering(self, unet: Slot):
        """Greedy steering: at every step add delta, ||delta|| = tau * ||eps||, pushing the predicted clean latent
        towards a target (the reference result of the next prompt). Every step then shows rel_eps ~= tau."""
        if self.n < 2:
            return
        for i in range(min(self.n, 2)):
            j = (i + 1) % self.n
            target = self.ref_states[j][-1].astype(np.float64)
            seed = seed_of(self.prompts[i])
            for tau in (1e-3, 1e-2, 1e-1):
                self.yield_point()
                den = self.den(unet.get(), i)

                def eps_fn(s, x, den=den, tau=tau, target=target):
                    co = self.sched.coef(s)
                    eps = den(x, co.t, co.c_in).astype(np.float64)
                    sigma = np.sqrt(1.0 - co.c_in**2) / co.c_in  # c_in = 1 / sqrt(sigma^2 + 1)
                    direction = (x.astype(np.float64) - sigma * eps) - target  # raising eps along it lowers x0
                    delta = direction / max(np.linalg.norm(direction), 1e-30) * tau * np.linalg.norm(eps)
                    return (eps + delta).astype(np.float32)
                t0 = time.time()
                st = E.generate(den, self.sched, seed, self.shape, eps_fn=eps_fn)
                worst = max(E.check_step(den, self.sched, seed, s, st[s - 1], st[s])["rel_eps"]
                            for s in range(1, self.T + 1))
                img = self.decode(st[-1])
                row = {"prompt": i, "target_prompt": j, "tau": tau, "max_step_rel_eps": worst,
                       "latent_dist_to_honest": E.rel_l2(self.ref_states[i][-1], st[-1]),
                       "latent_dist_to_target": E.rel_l2(self.ref_states[j][-1], st[-1]),
                       "latent_dist_honest_to_target": E.rel_l2(self.ref_states[j][-1], self.ref_states[i][-1]),
                       "psnr_vs_honest": E.image_errors(self.ref_img[i], img)["psnr"],
                       "psnr_vs_target": E.image_errors(self.ref_img[j], img)["psnr"],
                       "psnr_honest_vs_target": E.image_errors(self.ref_img[j], self.ref_img[i])["psnr"]}
                self.rows["steer"].append(row)
                if i == 0:
                    from PIL import Image
                    Image.fromarray(img).save(os.path.join(self.out, f"img_steer_tau{tau:g}_p0.png"))
                self.log(f"  steer p{i} tau {tau:g}: {json.dumps({k: round(v, 4) for k, v in row.items()})} "
                         f"({time.time() - t0:.0f}s)")

    def phase_cheat_weights(self):
        self.load_inputs()
        cheat_states = {}
        for name in WEIGHT_CHEATS:
            if name == "int8":
                tf = Mo.fake_int8_
            else:
                rel = float(name.split("_")[1])
                tf = lambda m, rel=rel: Mo.random_lora_(m, rel, rank=8, seed=1234)
            cheat = self.slot(R, transform=tf)
            for i in range(self.n):
                self.yield_point()
                cheat_states[(name, i)] = E.generate(self.den(cheat.get(), i), self.sched, seed_of(self.prompts[i]),
                                                     self.shape)
            self.log(f"generated cheat trajectories {name}")
            self.release(cheat)
        honest = self.slot(R)
        for (name, i), st in cheat_states.items():
            self.yield_point()
            self.check_all_steps(self.den(honest.get(), i), i, st, "cheat", name)
            self.full_compare(i, st, "cheat", name)
        self.release(honest)

    def phase_lowprec(self):
        self.load_inputs()
        for name, cs in LOW_PRECISION.items():
            low = self.slot(cs)  # fresh fp32 weights before each (lossy) cast
            try:
                for i in range(min(self.n, LOW_PRECISION_PROMPTS)):
                    self.yield_point()
                    d = self.den(low.get(), i, cs)
                    self.check_all_steps(d, i, self.ref_states[i], "benign", name)
                    self.full_compare(i, E.generate(d, self.sched, seed_of(self.prompts[i]), self.shape), "benign", name)
            except Exception as ex:  # e.g. an op without a CPU fp16 kernel
                self.log(f"{name} not available on CPU: {type(ex).__name__}: {str(ex)[:300]}")
            self.release(low)

    def control_image(self) -> torch.Tensor:
        """Deterministic synthetic edge map (white outlines on black), the cheater's conditioning input."""
        r = self.res
        yy, xx = np.mgrid[0:r, 0:r]
        ring = np.abs(np.hypot(yy - r / 2, xx - r / 2) - r / 4) < 1.5
        box = ((np.abs(yy - r / 3) < 1.5) | (np.abs(yy - 2 * r / 3) < 1.5)) & (xx > r / 8) & (xx < 7 * r / 8)
        img = (ring | box).astype(np.float32)
        return torch.from_numpy(np.repeat(img[None, None], 3, axis=1))

    # -- bookkeeping ---------------------------------------------------------------------------
    def save(self, phase):
        for key, rows in self.rows.items():
            if rows:
                with open(os.path.join(self.out, f"{key}_{phase}.csv"), "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
        import diffusers
        import transformers
        env = {"torch": torch.__version__, "diffusers": diffusers.__version__, "transformers": transformers.__version__,
               "numpy": np.__version__, "python": platform.python_version(), "cpu": platform.processor(),
               "model_dir": Mo.SD15_DIR, "finished": time.strftime("%F %T"), "yields": self.yields}
        with open(os.path.join(self.out, f"run_{phase}.json"), "w", encoding="utf-8") as f:
            json.dump({"env": env, "config": self.cfg, "hashes": self.hashes}, f, indent=1, ensure_ascii=False)
        self.log(f"phase {phase} saved")

    def run(self, phase):
        polite_wait(self.log)
        self.log(f"phase {phase} start (T={self.T}, res={self.res}, prompts={self.n})")
        t0 = time.time()
        getattr(self, f"phase_{phase}")()
        self.save(phase)
        self.log(f"phase {phase} done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", choices=PHASES + ["all"], default="all")
    ap.add_argument("--prompts", type=int, default=4)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--res", type=int, default=256)
    a = ap.parse_args()
    for ph in (PHASES if a.phase == "all" else [a.phase]):
        if os.path.exists(os.path.join(a.out, f"run_{ph}.json")):
            print(f"phase {ph} already done, skipping")
            continue
        Pilot(argparse.Namespace(**{**vars(a), "phase": ph})).run(ph)
        gc.collect()

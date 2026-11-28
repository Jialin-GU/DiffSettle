"""Gate experiment runner (cloud GPUs). Implements GATE.md; any departure goes to GATE_DEVIATIONS.md.

  prompts  : python exp/gate_run.py prompts --tsv PartiPrompts.tsv --out results/gate
  machine A: python exp/gate_run.py run --model sd15 --machine A --out results/gate
  machine B: python exp/gate_run.py run --model sd15 --machine B --out results/gate   (needs A's reference/)
  analysis : python exp/gate_run.py analyze --out results/gate
  CPU dry run of the whole pipeline (local SD1.5, tiny sizes, stand-ins for downloads):
             python exp/gate_run.py dryrun --out results/gate_dryrun

Every unit of work (setting x prompt) writes one JSON file under <out>/<model>/units/, so an
interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import gc
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from vgen import engine as E  # noqa: E402
from vgen import models as Mo  # noqa: E402
from vgen.spec import image_digest, latent_digest  # noqa: E402

# ----------------------------------------------------------------------------------------------
# Frozen design (GATE.md section 3/4)
# ----------------------------------------------------------------------------------------------
MODELS = {
    "sd15": dict(repo="stable-diffusion-v1-5/stable-diffusion-v1-5", rev="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
                 variant=None, res=512, steps=30, cfg=7.5, scale=Mo.SD15_LATENT_SCALE, sdxl=False,
                 swaps=[("Lykon/dreamshaper-8", "a7e52b98680b1ba8ff7bce97c7f9f2e2e5337917", "fp16"),
                        ("SG161222/Realistic_Vision_V5.1_noVAE", "1e9f017a7b1eaefb63a1900ea6c5953d2739fd21", None)],
                 lcm=("latent-consistency/lcm-lora-sdv1-5", "cf2fced511dbe7e26c8d1d397e728fbab875db4b"),
                 distilled=("nota-ai/bk-sdm-small", "572238db7ed3a10858900803f3fc8cca53e893e0", "fp16")),
    "sdxl": dict(repo="stabilityai/stable-diffusion-xl-base-1.0", rev="462165984030d82259a11f4367a4eed129e94a7b",
                 variant="fp16", res=1024, steps=30, cfg=5.0, scale=Mo.SDXL_LATENT_SCALE, sdxl=True,
                 swaps=[("SG161222/RealVisXL_V4.0", "26dfe44930964cd70d0a817b6d1cc945c130e38d", "fp16"),
                        ("Lykon/dreamshaper-xl-1-0", "41e6644752a8c9aa63930e6043c4fd83c7708420", "fp16")],
                 lcm=("latent-consistency/lcm-lora-sdxl", "a18548dd4956b174ec5b0d78d340c8dae0a129cd"),
                 distilled=("segmind/SSD-1B", "60987f37e94cd59c36b1cba832b9f97b57395a10", "fp16")),
}
REF = E.ComputeSettings(dtype="float16", attn="sdpa", cfg_batched=True, batch_pad=0, tf32=False, device="cuda")
BENIGN_A = {
    "B1": dataclasses.replace(REF, attn="sdpa_math"),
    "B2": dataclasses.replace(REF, attn="classic"),
    "B3": dataclasses.replace(REF, attn="sdpa_efficient"),
    "B4": dataclasses.replace(REF, dtype="bfloat16"),
    "B5": dataclasses.replace(REF, dtype="float32", tf32=False),
    "B6": dataclasses.replace(REF, dtype="float32", tf32=True),
    "B7": dataclasses.replace(REF, batch_pad=3),
    "B8": dataclasses.replace(REF, cfg_batched=False),
}
BENIGN_B = {"B9": REF, "B10": dataclasses.replace(REF, dtype="float32", tf32=False)}
LCM_WEIGHTS = (0.25, 0.5, 1.0)
SYN_LORA = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
N_PROMPTS = 50


def gate_seed(prompt: str) -> int:
    return int.from_bytes(hashlib.sha256(("VGEN-gate|" + prompt).encode()).digest()[:4], "big")


def _atomic_write(path: str, writer) -> None:
    """Write via a temporary file and os.replace, so a crash never leaves a truncated file under the final name."""
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def select_prompts(tsv_path: str) -> dict:
    """GATE.md: dedupe, sort by SHA-256 of the UTF-8 prompt, first 50 = gate prompts, 51..100 = swap prompts.

    Fields are read literally (quoting=csv.QUOTE_NONE): the official TSV contains prompts whose text starts with a
    double quote (row 1562: '"G I G G L E" painted ...'), and csv's default quote handling would silently alter such
    fields. Literal reading keeps every prompt byte-identical to the file (GATE_RUNNER_CHANGES items 7 and 10)."""
    with open(tsv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    uniq = sorted({r["Prompt"] for r in rows if r.get("Prompt")}, key=lambda p: hashlib.sha256(p.encode()).digest())
    with open(tsv_path, "rb") as f:
        tsv_sha = hashlib.sha256(f.read()).hexdigest()
    return {"source": "google-research/parti PartiPrompts.tsv", "tsv_sha256": tsv_sha, "n_unique": len(uniq),
            "prompts": uniq[:N_PROMPTS], "swap_prompts": uniq[N_PROMPTS:2 * N_PROMPTS],
            "seeds": [gate_seed(p) for p in uniq[:N_PROMPTS]]}


# ----------------------------------------------------------------------------------------------
# Model access (hub with pinned revisions on the cloud; local snapshot in the dry run)
# ----------------------------------------------------------------------------------------------
class Hub:
    def __init__(self, m: dict, dry: bool):
        self.m, self.dry = m, dry

    def unet(self, repo=None, rev=None, variant="__base__"):
        from diffusers import UNet2DConditionModel

        if self.dry:
            return Mo.load_unet(Mo.SD15_DIR)
        repo, rev = repo or self.m["repo"], rev or self.m["rev"]
        variant = self.m["variant"] if variant == "__base__" else variant
        return UNet2DConditionModel.from_pretrained(repo, subfolder="unet", revision=rev, variant=variant,
                                                    torch_dtype=torch.float32).eval()

    def vae(self):
        from diffusers import AutoencoderKL

        if self.dry:
            return Mo.load_vae(Mo.SD15_DIR)
        return AutoencoderKL.from_pretrained(self.m["repo"], subfolder="vae", revision=self.m["rev"],
                                             variant=self.m["variant"], torch_dtype=torch.float32).eval()

    def encode(self, prompts: list[str], device: str) -> list[dict]:
        if self.dry:
            return Mo.encode_sd15(prompts)
        from huggingface_hub import snapshot_download

        path = snapshot_download(self.m["repo"], revision=self.m["rev"],
                                 allow_patterns=["tokenizer*/*", "text_encoder*/*", "model_index.json"])
        if self.m["sdxl"]:
            return Mo.encode_sdxl(prompts, self.m["res"], self.m["res"], model_dir=path)
        return Mo.encode_sd15(prompts, model_dir=path)

    def lcm_unet(self, weight: float):
        """Base UNet with the LCM-LoRA fused at `weight` (via a pipeline, which owns the LoRA loader)."""
        from diffusers import DiffusionPipeline

        unet = self.unet()
        extra = {} if self.m["sdxl"] else {"safety_checker": None, "requires_safety_checker": False}
        pipe = DiffusionPipeline.from_pretrained(self.m["repo"], revision=self.m["rev"], variant=self.m["variant"],
                                                 unet=unet, torch_dtype=torch.float32, **extra)
        # weight_name given explicitly: without it diffusers lists the repo files online, which fails under
        # HF_HUB_OFFLINE=1 (docs/GATE_RUNNER_CHANGES.md, item 4). Both pinned LCM-LoRA revisions hold exactly this file.
        pipe.load_lora_weights(self.m["lcm"][0], revision=self.m["lcm"][1], adapter_name="lcm",
                               weight_name="pytorch_lora_weights.safetensors")
        pipe.fuse_lora(lora_scale=weight)
        pipe.unload_lora_weights()
        unet = pipe.unet
        del pipe
        return unet


# ----------------------------------------------------------------------------------------------
class Runner:
    def __init__(self, out: str, model: str, machine: str, dry: bool):
        self.dry, self.machine, self.model_key = dry, machine, model
        self.m = dict(MODELS[model])
        if dry:  # tiny CPU stand-in: local SD1.5, 128 px, 3 steps, 2 prompts
            self.m.update(res=128, steps=3)
        self.root = os.path.join(out, model)
        self.units = os.path.join(self.root, "units")
        self.refdir = os.path.join(self.root, "reference")
        os.makedirs(self.units, exist_ok=True)
        os.makedirs(self.refdir, exist_ok=True)
        with open(os.path.join(out, "prompts.json"), encoding="utf-8") as f:
            self.pr = json.load(f)
        self.prompts, self.swap_prompts = self.pr["prompts"], self.pr["swap_prompts"]
        self.n = len(self.prompts)
        self.T = self.m["steps"]
        self.shape = (1, 4, self.m["res"] // 8, self.m["res"] // 8)
        self.sched = {"euler_a": E.make_schedule("euler_a", self.T, eta=1.0), "ddim": E.make_schedule("ddim", self.T)}
        self.hub = Hub(self.m, dry)
        self.device = "cpu" if dry else "cuda"
        # Device of the fp32 VAE decode. Default "cpu" = original behaviour. "cuda" only if the user approves
        # (docs/GATE_RUNNER_CHANGES.md, item 3); models.decode keeps TF32 off for a CUDA decode.
        self.vae_device = "cpu" if dry else os.environ.get("VGEN_GATE_VAE_DEVICE", "cpu")
        if self.vae_device not in ("cpu", "cuda"):
            raise ValueError(f"VGEN_GATE_VAE_DEVICE must be cpu or cuda, got {self.vae_device!r}")
        self.log_path = os.path.join(self.root, f"log_{machine}.txt")

    # -- small helpers -----------------------------------------------------------------------------
    def log(self, msg):
        line = f"{time.strftime('%F %T')} [{self.model_key}/{self.machine}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def cs(self, s: E.ComputeSettings) -> E.ComputeSettings:
        if self.dry:  # CPU dry run: fp32 only, no TF32, no fused GPU kernels
            attn = s.attn if s.attn in ("sdpa", "sdpa_math", "classic") else "sdpa_math"
            return dataclasses.replace(s, device="cpu", dtype="float32", tf32=False, attn=attn, threads=min(s.threads, 8))
        return s

    def unit_path(self, *parts) -> str:
        # Portable file names: setting names such as "S1:Lykon/dreamshaper-8" contain ':' and '/', which crash the
        # write on Linux (missing sub-directory) and Windows (invalid name). Only the file name is sanitised; the
        # JSON payload keeps the original setting name. Names that were already safe are unchanged.
        # (docs/GATE_RUNNER_CHANGES.md, item 1)
        return os.path.join(self.units, "__".join(re.sub(r"[^A-Za-z0-9._=+-]", "_", str(p)) for p in parts) + ".json")

    def done(self, *parts) -> bool:
        return os.path.exists(self.unit_path(*parts))

    def write_unit(self, parts, payload):
        tmp = self.unit_path(*parts) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp, self.unit_path(*parts))

    def conditioning(self):
        if hasattr(self, "cond"):
            return
        texts = self.prompts + self.swap_prompts + [""]
        enc = self.hub.encode(texts, self.device)
        self.cond = dict(zip(texts, enc))

    def den(self, unet, cs, prompt, guidance=None):
        return E.GuidedDenoiser(unet, self.cond[prompt], self.cond[""], self.m["cfg"] if guidance is None else guidance, cs)

    def decode(self, latent) -> np.ndarray:
        if not hasattr(self, "vae"):
            self.vae = self.hub.vae().to(self.vae_device)
        return Mo.decode(self.vae, latent, self.m["scale"])  # fp32 decode (GATE.md)

    def ref_states(self, sampler, i):
        return list(np.load(os.path.join(self.refdir, f"{sampler}_p{i:02d}.npy")))

    def ref_image(self, sampler, i):
        from PIL import Image

        return np.asarray(Image.open(os.path.join(self.refdir, f"{sampler}_p{i:02d}.png")).convert("RGB"))

    def load_unet(self, cs, **kw):
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return E.configure_unet(self.hub.unet(**kw), self.cs(cs))

    # -- out-of-memory handling (PREREG_ADDENDUM 0: an OOM setting is "not evaluated"; GATE_RUNNER_CHANGES item 6) ----
    def guarded(self, keys, fn) -> bool:
        """Run fn(). On a CUDA out-of-memory error write one "oom" marker unit per (group, sampler, setting) key and go
        on with the next group. Other exceptions propagate. A later successful re-run removes stale markers."""
        err = None
        try:
            fn()
        except Exception as ex:  # noqa: BLE001 - re-raised below unless it is an OOM
            if not (isinstance(ex, torch.cuda.OutOfMemoryError) or "out of memory" in str(ex).lower()):
                raise
            err = f"{type(ex).__name__}: {str(ex)[:500]}"
        if err is not None:  # outside the except block, so the failed frame (and its UNet copy) can be freed
            peak = {}
            if torch.cuda.is_available():
                peak = {"peak_alloc_gb": torch.cuda.max_memory_allocated() / 2**30,
                        "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2**30,
                        "total_gb": torch.cuda.get_device_properties(0).total_memory / 2**30}
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            for group, sampler, name in keys:
                self.write_unit(("oom", group, sampler, name),
                                {"status": "oom", "group": group, "sampler": sampler, "setting": name,
                                 "model": self.model_key, "machine": self.machine, "error": err,
                                 "time": time.strftime("%F %T"), **peak})
                self.log(f"OOM {group} {sampler} {name}: recorded as not evaluated ({peak})")
            return False
        for group, sampler, name in keys:
            if self.done("oom", group, sampler, name):
                os.remove(self.unit_path("oom", group, sampler, name))
                self.log(f"{group} {sampler} {name}: completed on a re-run; stale OOM marker removed")
        return True

    # -- units ---------------------------------------------------------------------------------
    def reference(self, unet, sampler):
        from PIL import Image

        for i, p in enumerate(self.prompts):
            base = os.path.join(self.refdir, f"{sampler}_p{i:02d}")
            # resume only when all three files exist; each is written atomically, the digest file last
            # (machine B starts when every .sha256.json exists; GATE_RUNNER_CHANGES item 5)
            if all(os.path.exists(base + ext) for ext in (".npy", ".png", ".sha256.json")):
                continue
            st = E.generate(self.den(unet, self.cs(REF), p), self.sched[sampler], gate_seed(p), self.shape)
            img = self.decode(st[-1])
            _atomic_write(base + ".npy", lambda f: np.save(f, np.stack(st), allow_pickle=False))
            _atomic_write(base + ".png", lambda f: Image.fromarray(img).save(f, format="PNG"))
            digests = {"states": [latent_digest(x).hex() for x in st], "image": image_digest(img).hex()}
            _atomic_write(base + ".sha256.json", lambda f: f.write(json.dumps(digests).encode()))
            self.log(f"reference {sampler} p{i}")

    def benign(self, unet, name, cs, sampler="euler_a"):
        sched = self.sched[sampler]
        for i, p in enumerate(self.prompts):
            if self.done("benign", sampler, name, i):
                continue
            d = self.den(unet, self.cs(cs), p)
            ref = self.ref_states(sampler, i)
            steps = [E.check_step(d, sched, gate_seed(p), s, ref[s - 1], ref[s]) for s in range(1, self.T + 1)]
            st = E.generate(d, sched, gate_seed(p), self.shape)
            img = self.decode(st[-1])
            full = {**E.image_errors(self.ref_image(sampler, i), img, patch=8),
                    "rel_final_latent": E.rel_l2(ref[-1], st[-1]), "image_sha256": image_digest(img).hex()}
            self.write_unit(("benign", sampler, name, i), {"group": "benign", "setting": name, "sampler": sampler,
                                                            "prompt": i, "steps": steps, "full": full})
        self.log(f"benign {sampler} {name} done")

    def cheat(self, cheat_unet, verify_unet, name, group, sampler="euler_a", prompt_override=None, guidance=None,
              eps_fn_factory=None):
        sched = self.sched[sampler]
        for i, p in enumerate(self.prompts):
            if self.done(group, sampler, name, i):
                continue
            gen_prompt = prompt_override(i) if prompt_override else p
            d = self.den(cheat_unet, self.cs(REF), gen_prompt, guidance)
            st = E.generate(d, sched, gate_seed(p), self.shape, eps_fn=eps_fn_factory(d) if eps_fn_factory else None)
            v = self.den(verify_unet, self.cs(REF), p)
            steps = [E.check_step(v, sched, gate_seed(p), s, st[s - 1], st[s]) for s in range(1, self.T + 1)]
            img = self.decode(st[-1])
            full = {**E.image_errors(self.ref_image(sampler, i), img, patch=8),
                    "rel_final_latent": E.rel_l2(self.ref_states(sampler, i)[-1], st[-1]),
                    "image_sha256": image_digest(img).hex()}
            self.write_unit((group, sampler, name, i), {"group": group, "setting": name, "sampler": sampler,
                                                         "prompt": i, "steps": steps, "full": full})
        self.log(f"{group} {sampler} {name} done")

    def vae_checks(self):
        if self.done("vae", "all"):
            return
        import copy

        if not hasattr(self, "vae"):
            self.vae = self.hub.vae().to(self.vae_device)

        rows = []
        for i in range(self.n):
            lat, ref = self.ref_states("euler_a", i)[-1], self.ref_image("euler_a", i)
            for name, dt in (("fp16_decode", torch.float16), ("bf16_decode", torch.bfloat16)):
                if self.dry:
                    continue
                vae = copy.deepcopy(self.vae).to(self.device)
                z = torch.from_numpy((lat / self.m["scale"]).astype(np.float32)).to(self.device, dt)
                with torch.no_grad():
                    img = vae.to(dt).decode(z).sample.float()
                img = ((img / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                rows.append({"case": name, "prompt": i, **E.image_errors(ref, img, patch=8)})
                del vae
            rng = np.random.default_rng(i)
            for size in (16, 32):
                img = ref.copy()
                y = x = self.m["res"] // 2 - size // 2
                img[y:y + size, x:x + size] = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
                rows.append({"case": f"tamper_patch{size}", "prompt": i, **E.image_errors(ref, img, patch=8)})
        self.write_unit(("vae", "all"), {"rows": rows})

    # -- machine programs ------------------------------------------------------------------------
    def run_A(self):
        self.conditioning()
        base = self.load_unet(REF)
        for sampler in ("euler_a", "ddim"):
            self.reference(base, sampler)
        # benign settings that keep the fp16 weights
        for name in ("B1", "B2", "B3", "B7", "B8"):
            E.configure_unet(base, self.cs(BENIGN_A[name]))
            self.guarded([("benign", "euler_a", name)], lambda: self.benign(base, name, BENIGN_A[name]))
        E.configure_unet(base, self.cs(REF))
        # cheats that keep the weights
        cache = {}

        def lazy(d):
            def eps_fn(s, x):
                if s % 2 == 0 and "eps" in cache:
                    return cache["eps"]
                co = self.sched["euler_a"].coef(s)
                cache["eps"] = d(x, co.t, co.c_in)
                return cache["eps"]
            cache.clear()
            return eps_fn

        self.guarded([("other", "euler_a", "skip_even")],
                     lambda: self.cheat(base, base, "skip_even", "other", eps_fn_factory=lazy))
        self.guarded([("other", "euler_a", "prompt_swap")],
                     lambda: self.cheat(base, base, "prompt_swap", "other",
                                        prompt_override=lambda i: self.swap_prompts[i]))
        self.guarded([("other", "euler_a", "cfg_half")],
                     lambda: self.cheat(base, base, "cfg_half", "other", guidance=self.m["cfg"] / 2))
        self.guarded([("vae", "all", "all")], self.vae_checks)
        # weight-changing settings and cheats: separate UNet copies, verified with `base` (REF settings).
        # Each group loads its copy inside the guard, so an OOM while loading or running skips just that group.
        for name in ("B4", "B5", "B6"):
            samplers = ("euler_a", "ddim") if name == "B4" else ("euler_a",)
            if all(self.done("benign", sp, name, i) for sp in samplers for i in range(self.n)):
                continue

            def run_copy(name=name, samplers=samplers):
                u = self.load_unet(BENIGN_A[name])
                for sp in samplers:
                    self.benign(u, name, BENIGN_A[name], sampler=sp)
            self.guarded([("benign", sp, name) for sp in samplers], run_copy)
        for k, (repo, rev, variant) in enumerate(self.m["swaps"]):
            name = f"S{k + 1}:{repo}"

            def run_swap(k=k, repo=repo, rev=rev, variant=variant, name=name):
                u = self.load_unet(REF) if self.dry else self.load_unet(REF, repo=repo, rev=rev, variant=variant)
                if self.dry:
                    Mo.random_lora_(u, 0.1, seed=100 + k)  # stand-in for a fine-tune in the dry run
                for sampler in ("euler_a", "ddim"):
                    self.cheat(u, base, name, "swap", sampler=sampler)
            self.guarded([("swap", sp, name) for sp in ("euler_a", "ddim")], run_swap)
        for rel in SYN_LORA:
            def run_synlora(rel=rel):
                u = self.load_unet(REF)
                Mo.random_lora_(u, rel, rank=8, seed=1234)
                self.cheat(u, base, f"synlora_{rel:g}", "other")
            self.guarded([("other", "euler_a", f"synlora_{rel:g}")], run_synlora)

        def run_int8():
            u = self.load_unet(REF)
            Mo.fake_int8_(u)
            self.cheat(u, base, "int8", "other")
        self.guarded([("other", "euler_a", "int8")], run_int8)
        if not self.dry:
            for w in LCM_WEIGHTS:
                def run_lcm(w=w):
                    u = E.configure_unet(self.hub.lcm_unet(w), self.cs(REF))
                    self.cheat(u, base, f"lcm_lora_{w:g}", "other")
                self.guarded([("other", "euler_a", f"lcm_lora_{w:g}")], run_lcm)
            repo, rev, variant = self.m["distilled"]

            def run_distilled():
                u = self.load_unet(REF, repo=repo, rev=rev, variant=variant)
                self.cheat(u, base, f"distilled:{repo}", "other")
            self.guarded([("other", "euler_a", f"distilled:{repo}")], run_distilled)

    def run_B(self):
        self.conditioning()  # recomputed on machine B (part of the cross-GPU variation)
        for name, cs in BENIGN_B.items():
            cs = cs if not self.dry else dataclasses.replace(cs, threads=4)
            samplers = ("euler_a", "ddim") if name == "B9" else ("euler_a",)

            def run_setting(name=name, cs=cs, samplers=samplers):
                u = self.load_unet(cs)
                for sp in samplers:
                    self.benign(u, name, cs, sampler=sp)
            self.guarded([("benign", sp, name) for sp in samplers], run_setting)

    def run(self):
        self.log(f"start machine {self.machine}: {env_info(self.device)} vae_decode_device={self.vae_device}")
        env_path = os.path.join(self.root, f"env_{self.machine}.json")
        if os.path.exists(env_path):  # keep the first run's environment; later runs get a timestamped file
            env_path = os.path.join(self.root, f"env_{self.machine}_{time.strftime('%Y%m%d-%H%M%S')}.json")
        with open(env_path, "w", encoding="utf-8") as f:
            json.dump({**env_info(self.device, full=True), "vae_decode_device": self.vae_device}, f, indent=1)
        (self.run_A if self.machine == "A" else self.run_B)()
        self.log("machine program finished")


def env_info(device: str, full: bool = False) -> dict:
    import diffusers
    import transformers

    info = {"torch": torch.__version__, "diffusers": diffusers.__version__, "transformers": transformers.__version__,
            "python": platform.python_version(), "host": platform.node(), "device": device}
    if device == "cuda":
        info.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
        try:
            info["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                            capture_output=True, text=True).stdout.strip()
        except OSError:
            pass
    if full:
        info["pip_freeze"] = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True,
                                            text=True).stdout.splitlines()
    return info


# ----------------------------------------------------------------------------------------------
# Analysis (GATE.md section 1, 5, 6)
# ----------------------------------------------------------------------------------------------
def load_units(root: str) -> list[dict]:
    out = []
    for fn in sorted(os.listdir(os.path.join(root, "units"))):
        if fn.endswith(".json") and not fn.startswith(("vae", "oom")):
            with open(os.path.join(root, "units", fn), encoding="utf-8") as f:
                out.append(json.load(f))
    return out


def load_oom(root: str) -> list[dict]:
    """The "oom" marker units written by Runner.guarded (settings not evaluated because of GPU memory)."""
    out = []
    for fn in sorted(os.listdir(os.path.join(root, "units"))):
        if fn.startswith("oom__") and fn.endswith(".json"):
            with open(os.path.join(root, "units", fn), encoding="utf-8") as f:
                out.append(json.load(f))
    return out


def decision_inputs(mk: str) -> dict:
    """GATE.md section 1 uses, for each model, every benign setting and every swap model (Euler a, all prompts)."""
    return {"benign": list(BENIGN_A) + list(BENIGN_B),
            "swap": [f"S{k + 1}:{repo}" for k, (repo, _, _) in enumerate(MODELS[mk]["swaps"])]}


def missing_decision_units(units: list[dict], mk: str, n: int) -> dict:
    """{"group/setting": number of missing prompts} over the decision inputs (euler_a units)."""
    have = {(u["group"], u["setting"], u["prompt"]) for u in units if u["sampler"] == "euler_a"}
    miss = {}
    for g, names in decision_inputs(mk).items():
        for name in names:
            k = sum((g, name, i) not in have for i in range(n))
            if k:
                miss[f"{g}/{name}"] = k
    return miss


def analyze(out: str, models=("sd15", "sdxl")) -> str:
    lines = ["# 关卡结果（按 GATE.md 计算，自动生成）", ""]
    verdict_c1, c2_hits, per_step_ok = {}, [], {}
    for mk in models:
        root = os.path.join(out, mk)
        if not os.path.isdir(os.path.join(root, "units")):
            lines += [f"## {mk}：没有数据（未评估）", ""]
            verdict_c1[mk] = None
            continue
        units = [u for u in load_units(root) if u["sampler"] == "euler_a"]
        benign = [u for u in units if u["group"] == "benign"]
        swap = [u for u in units if u["group"] == "swap"]
        val = lambda r: math.inf if not math.isfinite(r["rel_eps"]) else r["rel_eps"]
        b_vals = [(val(r), u["setting"], u["prompt"], r["step"]) for u in benign for r in u["steps"]]
        s_vals = [(r["rel_eps"] if math.isfinite(r["rel_eps"]) else math.inf, u["setting"], u["prompt"], r["step"])
                  for u in swap for r in u["steps"]]
        lines += [f"## {mk}", ""]
        # Completeness first (GATE_RUNNER_CHANGES item 6): a missing decision input means no verdict for this model.
        pj = os.path.join(out, "prompts.json")
        if os.path.exists(pj):
            with open(pj, encoding="utf-8") as f:
                n_prompts = len(json.load(f)["prompts"])
        else:  # e.g. units staged elsewhere for analysis: infer the prompt count from the units themselves
            n_prompts = 1 + max((u["prompt"] for u in units), default=-1)
            lines += [f"（未找到 prompts.json：提示词数按单元推断为 {n_prompts}）", ""]
        missing, ooms = missing_decision_units(units, mk, n_prompts), load_oom(root)
        if ooms:
            lines += ["显存不足（OOM），记为未评估：", ""] + [
                f"- {o['group']} / {o['sampler']} / {o['setting']}（{o['machine']} 机，显存峰值 "
                f"{o.get('peak_reserved_gb', float('nan')):.1f} GB / {o.get('total_gb', float('nan')):.1f} GB）"
                for o in ooms] + [""]
        if missing:
            lines += ["**本模型的条件一：未完成。**判定所需的单元不全（PREREG_ADDENDUM 第 0 节：任一良性设置未评估，"
                      "该模型的条件一判为未完成；其余数值只报告，不作判定）：", ""] + [
                f"- {key}：缺 {k} / {n_prompts} 个提示词" for key, k in missing.items()] + [""]
        if not b_vals or not s_vals:
            lines += ["良性组或换模型组没有数据（未评估）。", ""]
            verdict_c1[mk] = None
            continue
        bmax, smin = max(b_vals), min(s_vals)
        ratio = smin[0] / bmax[0] if bmax[0] > 0 else math.inf
        verdict_c1[mk] = None if missing else ratio >= 10
        tag = "（只报告：单元不全）" if missing else ""
        lines += [f"- 良性组单步误差最大值{tag}：{bmax[0]:.3e}（设置 {bmax[1]}，提示词 {bmax[2]}，第 {bmax[3]} 步）",
                  f"- 换模型组单步误差最小值{tag}：{smin[0]:.3e}（{smin[1]}，提示词 {smin[2]}，第 {smin[3]} 步）",
                  f"- **分离比 = {ratio:.2f}**（要求 ≥ 10）→ " + ("条件一未完成（单元不全）" if missing else
                                                         f"条件一{'成立' if ratio >= 10 else '不成立'}"), ""]
        # per-step view
        ok_all, rows = True, []
        for s in range(1, max(r[3] for r in b_vals) + 1):
            bm = max(v[0] for v in b_vals if v[3] == s)
            sm = min(v[0] for v in s_vals if v[3] == s)
            rows.append(f"| {s} | {bm:.2e} | {sm:.2e} | {sm / bm if bm > 0 else math.inf:.1f} |")
            ok_all &= (sm / bm if bm > 0 else math.inf) >= 10
        per_step_ok[mk] = None if missing else ok_all
        lines += ["逐步口径（辅助）：", "", "| 步 | 良性最大 | 换模型最小 | 比值 |", "|---|---|---|---|", *rows,
                  "", f"逐步口径{'成立' if ok_all else '不成立'}{'（只报告：单元不全）' if missing else ''}。", ""]
        # per-setting summaries
        lines += ["| 组 | 设置 | 单步误差中位数 | 单步误差最大 | 整图 PSNR 中位数（dB） | 整图最大像素差中位数 |", "|---|---|---|---|---|---|"]
        for g in ("benign", "swap", "other"):
            for name in sorted({u["setting"] for u in units if u["group"] == g}):
                us = [u for u in units if u["group"] == g and u["setting"] == name]
                errs = [r["rel_eps"] for u in us for r in u["steps"]]
                ps = [u["full"]["psnr"] for u in us]
                mx = [u["full"]["max_abs"] for u in us]
                lines.append(f"| {g} | {name} | {np.median(errs):.2e} | {max(errs):.2e} | "
                             f"{np.median(ps):.1f} | {np.median(mx):.0f} |")
                if g == "benign" and np.median(ps) < 30:
                    c2_hits.append(f"{mk}/{name}（PSNR 中位数 {np.median(ps):.1f} dB）")
        lines.append("")
    c2 = bool(c2_hits)
    fails = [mk for mk in models if verdict_c1.get(mk) is False]
    if any(verdict_c1.get(mk) is None for mk in models):
        verdict = "未完成"
    elif not fails and c2:
        verdict = "过关"
    elif fails and (len(fails) < len(models) or all(per_step_ok.get(mk, False) for mk in fails)):
        verdict = "部分过关"  # GATE.md 1: condition 1 holds for one model only, or only the per-step view holds
    else:
        verdict = "不过关"
    lines[1:1] = ["", f"**判定：{verdict}**", "",
                  f"- 条件一（两个模型分离比都 ≥ 10）：{verdict_c1}",
                  f"- 条件二（存在良性设置整图 PSNR 中位数 < 30 dB）：{'成立：' + '、'.join(c2_hits) if c2 else '不成立'}",
                  f"- 逐步口径：{per_step_ok}", ""]
    text = "\n".join(lines)
    with open(os.path.join(out, "GATE_RESULTS.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--tsv", required=True)
    p.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", choices=list(MODELS), required=True)
    r.add_argument("--machine", choices=["A", "B"], required=True)
    r.add_argument("--out", required=True)
    a_ = sub.add_parser("analyze")
    a_.add_argument("--out", required=True)
    d = sub.add_parser("dryrun")
    d.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "prompts":
        os.makedirs(a.out, exist_ok=True)
        sel = select_prompts(a.tsv)
        path = os.path.join(a.out, "prompts.json")
        data = json.dumps(sel, indent=1, ensure_ascii=False).encode("utf-8")
        if os.path.exists(path):  # never replace the sample of a run in progress (GATE_RUNNER_CHANGES item 5)
            with open(path, "rb") as f:
                old = f.read()
            if old != data and json.loads(old) != sel:
                raise SystemExit(f"{path} exists with different content (another TSV?); refusing to overwrite it")
            print(f"{path} already exists with the same content; unchanged")
            return
        _atomic_write(path, lambda f: f.write(data))
        print(f"selected {len(sel['prompts'])} prompts from {sel['n_unique']} unique; tsv sha256 {sel['tsv_sha256']}")
    elif a.cmd == "run":
        Runner(a.out, a.model, a.machine, dry=False).run()
    elif a.cmd == "analyze":
        print(analyze(a.out))
    else:  # CPU dry run: two built-in prompts, local SD1.5, fp32, stand-ins for downloaded models
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.makedirs(a.out, exist_ok=True)
        pr = ["a red fox sitting in fresh snow, golden hour photograph",
              "a bowl of ramen with a soft-boiled egg, studio lighting"]
        with open(os.path.join(a.out, "prompts.json"), "w", encoding="utf-8") as f:
            json.dump({"source": "dry run", "prompts": pr, "swap_prompts": pr[::-1],
                       "seeds": [gate_seed(x) for x in pr]}, f, indent=1)
        for machine in ("A", "B"):
            Runner(a.out, "sd15", machine, dry=True).run()
        print(analyze(a.out, models=("sd15",)))


if __name__ == "__main__":
    main()

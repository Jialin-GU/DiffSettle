"""Shared utilities for the W2 GPU experiment runners: smoke_run (E0), matrix_run (E2/E2b), cert_run (E3),
steer_run (E4).

Conventions follow docs/PREREG_ADDENDUM.md section 0 and reuse exp/gate_run.py wherever the gate already defines
something (prompt hashing, seeds, the reference configuration R, model access), so ranks, seeds and settings agree
with the gate run.

Results root (on the shared directory; both machines write into it, each into its own sub-trees):
    <root>/prompts/prompts_ranked.json   every ranked PartiPrompt (rank = 1-based position)
    <root>/gate/                         exp/gate_run.py --out
    <root>/smoke/<machine>/              E0
    <root>/e2/  <root>/e3/  <root>/e4/   E2 (+E2b), E3, E4
    <root>/queue/                        queue markers and logs (exp/queue_*.sh)
docs/RUNNERS.md has the full layout and the JSON schemas.

CLI helpers used by the queue scripts:
    python exp/common.py prompts --tsv PartiPrompts.tsv --root <root> [--gate-prompts <root>/gate/prompts.json]
    python exp/common.py gate-ref-ready --gate-out <root>/gate --model sd15 [--verify]
    python exp/common.py env --device cuda --out <file>
    python exp/common.py dry-tsv --out results/dryrun/PartiPrompts_dryrun.tsv
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import gc
import glob
import hashlib
import io
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass

PROJECT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)

if "--dry" in sys.argv or "dry-tsv" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU rehearsal: never touch a local GPU (set before CUDA initialises)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from exp import gate_run as G  # noqa: E402
from vgen import engine as E  # noqa: E402
from vgen import models as Mo  # noqa: E402
from vgen.spec import image_digest, latent_digest  # noqa: E402
from vgen.trace import commit  # noqa: E402

EXIT_REFUSED = 3  # a precondition is not met (tau table not frozen, inputs incomplete, ...)
EXIT_ENV = 4  # wrong environment (no CUDA, GPU does not match the machine label, ...)


class RefusedError(RuntimeError):
    """A runner refuses to proceed (maps to exit code 3)."""


class EnvError(RuntimeError):
    """The environment is not the one the runner expects (maps to exit code 4)."""


# ----------------------------------------------------------------------------------------------
# Small helpers: hashing, names, atomic JSON
# ----------------------------------------------------------------------------------------------
def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: str) -> str:
    return Mo.file_sha256(path)


def safe_name(s) -> str:
    """Portable file-name component (same rule as gate_run.Runner.unit_path)."""
    return re.sub(r"[^A-Za-z0-9._=+-]", "_", str(s))


def other_machine(m: str) -> str:
    return {"A": "B", "B": "A"}[m]


def jsonable(o):
    """Strict-JSON view: numpy scalars/arrays -> Python, non-finite floats -> None (callers keep explicit flags)."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    return o


def write_bytes_atomic(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path: str, payload, indent=None) -> None:
    data = json.dumps(jsonable(payload), indent=indent, ensure_ascii=False, allow_nan=False)
    write_bytes_atomic(path, data.encode("utf-8"))


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fnum(v) -> float:
    """JSON number or null -> float (null means non-finite, i.e. +inf for error statistics)."""
    return math.inf if v is None else float(v)


# ----------------------------------------------------------------------------------------------
# Structured logging: one human-readable line per event on stdout and in <dir>/<machine>.log,
# plus a JSON record per event in <dir>/<machine>.jsonl
# ----------------------------------------------------------------------------------------------
def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


class RunLog:
    def __init__(self, logdir: str, exp: str, machine: str, phase: str = ""):
        os.makedirs(logdir, exist_ok=True)
        self.exp, self.machine, self.phase = exp, machine, phase
        self.txt = os.path.join(logdir, f"{machine}.log")
        self.jsonl = os.path.join(logdir, f"{machine}.jsonl")

    def _emit(self, level: str, event: str, msg: str, fields: dict) -> None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        tag = "/".join(x for x in (self.exp, self.machine, self.phase) if x)
        extra = " ".join(f"{k}={_fmt(v)}" for k, v in fields.items())
        line = f"{ts} [{tag}] {level} {event}" + (f": {msg}" if msg else "") + (f" | {extra}" if extra else "")
        print(line, flush=True)
        with open(self.txt, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        rec = {"ts": ts, "unix": round(time.time(), 3), "level": level, "exp": self.exp, "machine": self.machine,
               "phase": self.phase, "event": event, "msg": msg, "fields": jsonable(fields)}
        with open(self.jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")

    def info(self, event: str, msg: str = "", **fields) -> None:
        self._emit("INFO", event, msg, fields)

    def warn(self, event: str, msg: str = "", **fields) -> None:
        self._emit("WARN", event, msg, fields)

    def error(self, event: str, msg: str = "", **fields) -> None:
        self._emit("ERROR", event, msg, fields)


# ----------------------------------------------------------------------------------------------
# Prompts (PREREG section 0): PartiPrompts, deduplicated, sorted by SHA-256 of the UTF-8 bytes, ranks from 1
# ----------------------------------------------------------------------------------------------
PROMPTS_SCHEMA = "vgen-w2-prompts-v1"
RANGES = {"gate": (1, 50), "gate_swap": (51, 100), "e3_calib": (101, 140), "e3_test": (141, 440),
          "e2_sd15": (441, 460), "e2_sdxl": (441, 450), "e4": (461, 490)}
MAX_RANK = max(hi for _, hi in RANGES.values())


def prompt_sort_key(prompt: str) -> bytes:
    """Identical to the sort key of gate_run.select_prompts."""
    return hashlib.sha256(prompt.encode()).digest()


def rank_prompts(tsv_path: str) -> dict:
    """All unique prompts in rank order (index 0 = rank 1), exactly as gate_run.select_prompts orders them."""
    with open(tsv_path, encoding="utf-8") as f:
        # literal fields (GATE_RUNNER_CHANGES items 7 and 10): the official TSV has prompts starting with a quote
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    uniq = sorted({r["Prompt"] for r in rows if r.get("Prompt")}, key=prompt_sort_key)
    return {"schema": PROMPTS_SCHEMA, "source": "google-research/parti PartiPrompts.tsv",
            "tsv_sha256": file_sha256(tsv_path), "n_unique": len(uniq),
            "ranges": {k: list(v) for k, v in RANGES.items()}, "prompts": uniq}


def select_ranks(ranked: dict, rng, limit: int | None = None) -> list[tuple[int, str]]:
    """Inclusive 1-based rank range (a RANGES key or a (lo, hi) pair) -> [(rank, prompt)]; limit = first N (dry runs)."""
    lo, hi = RANGES[rng] if isinstance(rng, str) else rng
    if hi > len(ranked["prompts"]):
        raise ValueError(f"rank {hi} requested but only {len(ranked['prompts'])} unique prompts")
    out = [(r, ranked["prompts"][r - 1]) for r in range(lo, hi + 1)]
    return out[:limit] if limit else out


def e4_pairs(ranked: dict, limit: int | None = None) -> list[dict]:
    """PREREG 3: source i = rank 461 + i, target = rank 461 + ((i + 15) mod 30). With a limit of n (dry runs only)
    the same rule becomes (i + n // 2) mod n, which is exactly the PREREG rule for n = 30."""
    src = select_ranks(ranked, "e4", limit)
    n = len(src)
    return [{"i": i, "src_rank": src[i][0], "src": src[i][1],
             "tgt_rank": src[(i + n // 2) % n][0], "tgt": src[(i + n // 2) % n][1]} for i in range(n)]


def ranked_path(root: str) -> str:
    return os.path.join(root, "prompts", "prompts_ranked.json")


def check_gate_prompts(ranked: dict, gate_prompts_path: str) -> str:
    """The gate's prompts.json must be ranks 1-50 (+ 51-100 swap prompts) of the same TSV."""
    g = read_json(gate_prompts_path)
    if g.get("source") == "dry run":
        return "gate prompts.json is the gate dry run's built-in list; not compared"
    if g.get("tsv_sha256") != ranked["tsv_sha256"]:
        raise RefusedError(f"TSV hash differs from the gate's prompts.json ({g.get('tsv_sha256')})")
    if g["prompts"] != ranked["prompts"][:len(g["prompts"])] or g["swap_prompts"] != ranked["prompts"][50:100]:
        raise RefusedError("gate prompts.json does not match ranks 1-100 of the ranked list")
    if g["seeds"] != [G.gate_seed(p) for p in g["prompts"]]:
        raise RefusedError("gate prompts.json seeds do not match gate_seed()")
    return "ranks 1-100 and seeds agree with the gate's prompts.json"


def write_ranked(root: str, tsv: str, gate_prompts: str | None = None) -> tuple[str, bool, str]:
    """Write <root>/prompts/prompts_ranked.json once; later calls only check that the TSV is unchanged."""
    path = ranked_path(root)
    new = rank_prompts(tsv)
    note = check_gate_prompts(new, gate_prompts) if gate_prompts and os.path.exists(gate_prompts) else "no gate check"
    if new["n_unique"] < MAX_RANK:
        raise RefusedError(f"only {new['n_unique']} unique prompts; the experiments need ranks up to {MAX_RANK}")
    if os.path.exists(path):
        old = read_json(path)
        if old["tsv_sha256"] != new["tsv_sha256"] or old["prompts"] != new["prompts"]:
            raise RefusedError(f"{path} exists and was built from a different TSV; refusing to overwrite")
        return path, False, note
    write_json(path, new, indent=1)
    return path, True, note


def load_ranked(root: str) -> dict:
    path = ranked_path(root)
    if not os.path.exists(path):
        raise RefusedError(f"{path} missing; run: python exp/common.py prompts --tsv PartiPrompts.tsv --root {root}")
    return read_json(path)


# ----------------------------------------------------------------------------------------------
# Seeds
# ----------------------------------------------------------------------------------------------
def job_seed(prompt: str) -> int:
    """PREREG 0: identical to GATE.md, int.from_bytes(SHA-256("VGEN-gate|" + prompt)[:4], "big")."""
    return G.gate_seed(prompt)


def e4_direction_seed(prompt: str) -> int:
    """Seed of the E4 random-direction control (PREREG 3: 'SHA-256 derived'); one per source prompt, shared by all
    budgets b, so that the controls differ only in magnitude. Per-step direction: derive_gaussian(seed, tag, s)."""
    return int.from_bytes(hashlib.sha256(("VGEN-E4-randdir|" + prompt).encode()).digest()[:4], "big")


E4_DIRECTION_TAG = "e4-randdir"


# ----------------------------------------------------------------------------------------------
# Compute configurations: R* (= gate REF) and the six (machine, dtype) configurations of E2
# ----------------------------------------------------------------------------------------------
R_STAR = G.REF  # UNet fp16, SDPA default, batch 1, CFG batched, TF32 off (VAE fp32, Euler a eta=1, 30 steps)
DTYPE_KEYS = ("fp16", "bf16", "fp32")


def settings_for_dtype(d: str) -> E.ComputeSettings:
    return {"fp16": R_STAR, "bf16": dataclasses.replace(R_STAR, dtype="bfloat16"),
            "fp32": dataclasses.replace(R_STAR, dtype="float32", tf32=False)}[d]


@dataclass(frozen=True)
class ComputeConfig:
    name: str  # "A-fp16", ...
    machine: str
    dtype: str  # fp16 | bf16 | fp32
    settings: E.ComputeSettings

    def as_dict(self) -> dict:
        return {"name": self.name, "machine": self.machine, "dtype": self.dtype, "settings": self.settings.as_dict()}


CONFIGS = {f"{m}-{d}": ComputeConfig(f"{m}-{d}", m, d, settings_for_dtype(d)) for m in ("A", "B") for d in DTYPE_KEYS}


def machine_configs(machine: str, dtypes=DTYPE_KEYS) -> list[ComputeConfig]:
    return [CONFIGS[f"{machine}-{d}"] for d in dtypes]


def rstar_config(machine: str) -> ComputeConfig:
    return CONFIGS[f"{machine}-fp16"]


def runtime_settings(cs: E.ComputeSettings, mode: str, real_dtype: bool = False, threads: int = 4) -> E.ComputeSettings:
    """Settings actually used. Real runs: unchanged. CPU rehearsal: CPU, no TF32, CPU attention kernels, 4 threads and,
    for real SD1.5 weights, fp32 only (like gate_run's dry run); tiny stand-in models keep their dtype."""
    if mode == "real":
        return cs
    attn = cs.attn if cs.attn in ("sdpa", "sdpa_math", "classic") else "sdpa_math"
    return dataclasses.replace(cs, device="cpu", tf32=False, attn=attn, threads=threads,
                               dtype=cs.dtype if real_dtype else "float32")


# ----------------------------------------------------------------------------------------------
# Model access. Real runs: gate_run.Hub (pinned HF revisions, offline cache). CPU rehearsal ("dry"): local SD1.5 via
# the gate Hub's dry mode; SDXL -> tiny random SDXL-architecture UNet + tiny VAE (labelled stand-in). Tests: "tiny".
# ----------------------------------------------------------------------------------------------
class ModelSet:
    def __init__(self, key: str, mode: str, steps: int | None = None, res: int | None = None):
        self.key = key
        self.m = dict(G.MODELS[key])
        self.mode = "tiny" if (mode == "tiny" or (mode == "dry" and key == "sdxl")) else mode
        if self.mode == "dry":
            self.m.update(res=res or 128, steps=steps or 4)
        elif self.mode == "tiny":
            self.m.update(res=64, steps=steps or 4)
        elif steps:  # real runs: only the smoke test may shorten trajectories
            self.m.update(steps=steps)
        self.T, self.res, self.cfg, self.scale = self.m["steps"], self.m["res"], self.m["cfg"], self.m["scale"]
        self.sdxl = self.m["sdxl"]
        self.shape = (1, 4, self.res // 8, self.res // 8)
        self.hub = None if self.mode == "tiny" else G.Hub(self.m, dry=self.mode == "dry")
        self.stand_in = self.mode != "real"
        if self.mode == "real":
            self.label = f"{self.m['repo']}@{self.m['rev']}"
        elif self.mode == "dry":
            self.label = f"DRY-RUN: local SD1.5 snapshot {Mo.SD15_DIR} ({self.res}px, T={self.T}, fp32 CPU)"
        else:
            self.label = (f"STAND-IN: tiny random {'SDXL' if self.sdxl else 'SD1.5'}-architecture UNet + tiny VAE "
                          f"(no {key} weights in this mode; numbers meaningless)")

    def describe(self) -> dict:
        return {"key": self.key, "repo": self.m["repo"], "rev": self.m["rev"], "variant": self.m["variant"],
                "mode": self.mode, "stand_in": self.stand_in, "label": self.label, "res": self.res,
                "steps": self.T, "cfg": self.cfg, "latent_scale": self.scale}

    def unet(self):
        if self.mode == "tiny":
            return Mo.tiny_unet(seed=0, sdxl=self.sdxl)
        return self.hub.unet()

    def vae(self):
        if self.mode == "tiny":
            return Mo.tiny_vae(seed=0)
        return self.hub.vae()

    def encode(self, prompts: list[str]) -> list[dict]:
        if self.mode == "tiny":
            return [Mo.tiny_cond(p, sdxl=self.sdxl) for p in prompts]
        return self.hub.encode(prompts, "cpu")  # text encoders run on the CPU in fp32, as in the gate

    def schedule(self) -> E.Schedule:
        return E.make_schedule("euler_a", self.T, eta=1.0)

    def job(self, prompt: str, seed: int, guidance: float | None = None) -> dict:
        """Job descriptor (leaf 0 of the commitment): what the requester asked for."""
        model = self.label if self.stand_in else f"{self.m['repo']}@{self.m['rev']}"
        return {"protocol": "vgen-v1", "model": model, "unet_variant": self.m["variant"], "prompt": prompt,
                "negative": "", "seed": int(seed), "sampler": "euler_a", "eta": 1.0, "num_steps": self.T,
                "guidance": float(self.cfg if guidance is None else guidance), "shape": list(self.shape),
                "vae_decode": "float32"}


# ----------------------------------------------------------------------------------------------
# Memory / device helpers
# ----------------------------------------------------------------------------------------------
def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def free_ram_gb() -> float:
    try:
        import psutil

        return psutil.virtual_memory().available / 2**30
    except ImportError:
        pass
    if os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20
    return math.inf


_RAM_WAITS = [0]


def wait_for_memory(need_gb: float, log: RunLog, poll_s: int = 60, max_wait_min: int = 180) -> None:
    """CPU-rehearsal guard before loading SD1.5: wait while free RAM is below need_gb.
    On the local Windows machine this is exp/cpu_pilot.polite_wait (its RAM probe and lock courtesy).
    Like the pilot (8 GB before starting, 4 GB at its yield points), later loads in the same process -- which already
    holds the memory it freed -- need half the threshold."""
    if need_gb <= 0:
        return
    if _RAM_WAITS[0] > 0:
        need_gb = need_gb / 2
    _RAM_WAITS[0] += 1
    if sys.platform == "win32":
        from exp.cpu_pilot import polite_wait

        polite_wait(lambda m: log.info("ram_guard", m), need_phys=need_gb, max_wait_min=max_wait_min)
        return
    t0 = time.time()
    while free_ram_gb() < need_gb:
        if time.time() - t0 > max_wait_min * 60:
            raise EnvError(f"free RAM stayed below {need_gb} GB for {max_wait_min} min")
        log.info("ram_guard", f"waiting: {free_ram_gb():.1f} GB free, need {need_gb}")
        time.sleep(poll_s)


def limit_cpu_affinity(n: int) -> None:
    """CPU rehearsal: keep this process on n logical CPUs (even if a library starts more threads)."""
    try:
        import psutil

        p = psutil.Process()
        cpus = p.cpu_affinity()
        if len(cpus) > n:
            p.cpu_affinity(cpus[:n])
    except Exception:  # psutil missing or affinity unsupported: torch.set_num_threads still applies
        pass


GPU_PATTERNS = {"A": "4090", "B": "A800|A100|H800|H100|L40S|3090"}


def check_gpu(machine: str, log: RunLog | None = None) -> str:
    """Refuse to run if the GPU does not match the machine label (a mislabelled machine would silently break every
    cross-machine comparison). Override the pattern with VGEN_GPU_<M>_PATTERN, or set VGEN_ALLOW_GPU_MISMATCH=1."""
    if not torch.cuda.is_available():
        raise EnvError("CUDA is not available (real runs need a GPU; use --dry for the CPU rehearsal)")
    name = torch.cuda.get_device_name(0)
    pat = os.environ.get(f"VGEN_GPU_{machine}_PATTERN", GPU_PATTERNS[machine])
    if not re.search(pat, name, re.I):
        msg = f"machine {machine} expects a GPU matching /{pat}/ but this is {name!r}"
        if os.environ.get("VGEN_ALLOW_GPU_MISMATCH") != "1":
            raise EnvError(msg)
        if log:
            log.warn("gpu_mismatch_allowed", msg)
    return name


# ----------------------------------------------------------------------------------------------
# Provenance: code hashes, frozen documents, environment capture
# ----------------------------------------------------------------------------------------------
def code_digest() -> dict:
    files = sorted(glob.glob(os.path.join(PROJECT, "vgen", "*.py")) + glob.glob(os.path.join(PROJECT, "exp", "*.py"))
                   + glob.glob(os.path.join(PROJECT, "exp", "*.sh")))
    per = {os.path.relpath(f, PROJECT).replace("\\", "/"): file_sha256(f) for f in files}
    combined = sha256_bytes("\n".join(f"{h}  {k}" for k, h in sorted(per.items())).encode())
    return {"combined": combined, "files": per}


def frozen_doc_hashes() -> dict:
    out = {}
    for rel, rec in (("GATE.md", "GATE.sha256"), ("docs/PREREG_ADDENDUM.md", "docs/PREREG_ADDENDUM.sha256")):
        p, r = os.path.join(PROJECT, rel), os.path.join(PROJECT, rec)
        recorded = None
        if os.path.exists(r):
            with open(r, encoding="utf-8") as f:
                recorded = (f.read().split() or [None])[0]
        actual = file_sha256(p) if os.path.exists(p) else None
        out[rel] = {"sha256": actual, "recorded": recorded, "matches": actual is not None and actual == recorded}
    return out


def capture_env(device: str, extra: dict | None = None) -> dict:
    """GPU, driver, CUDA/cuDNN, library versions, pip freeze, selected env vars, code and frozen-doc hashes."""
    info = G.env_info(device, full=True)
    info.update(numpy=np.__version__, platform=platform.platform(), arch=platform.machine(),
                cpu=platform.processor(), cpu_count=os.cpu_count(), free_ram_gb=round(free_ram_gb(), 2),
                time=now_iso(), argv=sys.argv, torch_threads=torch.get_num_threads(),
                env_vars={k: os.environ.get(k) for k in (
                    "CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE", "HF_HOME", "HF_HUB_CACHE", "HF_ENDPOINT",
                    "VGEN_CLIP_PATH", "VGEN_GATE_VAE_DEVICE", "PYTORCH_CUDA_ALLOC_CONF", "OMP_NUM_THREADS")},
                code=code_digest(), frozen_docs=frozen_doc_hashes())
    if device == "cuda" and torch.cuda.is_available():
        info["gpus"] = [{"index": i, "name": torch.cuda.get_device_name(i),
                         "total_gb": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 2),
                         "capability": list(torch.cuda.get_device_capability(i))}
                        for i in range(torch.cuda.device_count())]
        try:
            q = "name,driver_version,memory.total,pcie.link.gen.current,clocks.max.sm,power.limit"
            info["nvidia_smi"] = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv"],
                                                capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            info["nvidia_smi"] = None
    if extra:
        info.update(extra)
    return info


# ----------------------------------------------------------------------------------------------
# Trajectories on disk: states.npy (T+1,1,4,h,w) float32, image.png (fp32 VAE decode), manifest.json (written last,
# holds the SHA-256 of both files, the canonical per-state digests and the Merkle commitment root)
# ----------------------------------------------------------------------------------------------
TRAJ_SCHEMA = "vgen-w2-traj-v1"
STATES_FILE, IMAGE_FILE, MANIFEST_FILE = "states.npy", "image.png", "manifest.json"


class ManifestError(RuntimeError):
    pass


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def _png_bytes(img: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def save_trajectory(path: str, states: list[np.ndarray], image: np.ndarray | None, meta: dict,
                    job: dict | None = None) -> dict:
    arr = np.stack(states).astype(np.float32)
    data = _npy_bytes(arr)
    write_bytes_atomic(os.path.join(path, STATES_FILE), data)
    files = {STATES_FILE: {"sha256": sha256_bytes(data), "bytes": len(data)}}
    if image is not None:
        png = _png_bytes(image)
        write_bytes_atomic(os.path.join(path, IMAGE_FILE), png)
        files[IMAGE_FILE] = {"sha256": sha256_bytes(png), "bytes": len(png)}
    man = {"schema": TRAJ_SCHEMA, "created": now_iso(), **meta, "num_states": int(arr.shape[0]),
           "state_shape": list(arr.shape[1:]), "finite": bool(np.isfinite(arr).all()),
           "state_digests": [latent_digest(s).hex() for s in arr],
           "image_digest": image_digest(image).hex() if image is not None else None, "files": files,
           "job": job, "merkle_root": None}
    if job is not None and image is not None:
        man["merkle_root"] = commit(job, list(arr), image).root.hex()
    write_json(os.path.join(path, MANIFEST_FILE), man, indent=1)
    return man


def trajectory_done(path: str) -> bool:
    mp = os.path.join(path, MANIFEST_FILE)
    if not os.path.exists(mp):
        return False
    try:
        man = read_json(mp)
    except (OSError, ValueError):
        return False
    return all(os.path.exists(os.path.join(path, f)) for f in man.get("files", {}))


def load_trajectory(path: str, verify: bool = True, need_image: bool = True):
    """-> (manifest, states list, image or None). verify=True checks both files against the manifest's SHA-256."""
    man = read_json(os.path.join(path, MANIFEST_FILE))
    with open(os.path.join(path, STATES_FILE), "rb") as f:
        data = f.read()
    if verify and sha256_bytes(data) != man["files"][STATES_FILE]["sha256"]:
        raise ManifestError(f"{path}/{STATES_FILE}: SHA-256 does not match the manifest")
    states = list(np.load(io.BytesIO(data), allow_pickle=False))
    image = None
    if need_image and IMAGE_FILE in man["files"]:
        from PIL import Image

        with open(os.path.join(path, IMAGE_FILE), "rb") as f:
            png = f.read()
        if verify and sha256_bytes(png) != man["files"][IMAGE_FILE]["sha256"]:
            raise ManifestError(f"{path}/{IMAGE_FILE}: SHA-256 does not match the manifest")
        image = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    return man, states, image


def manifest_sha256(path: str) -> str:
    return file_sha256(os.path.join(path, MANIFEST_FILE))


# ----------------------------------------------------------------------------------------------
# Single-step verification rows (GATE.md section 2) in strict JSON
# ----------------------------------------------------------------------------------------------
def step_row(r: dict) -> dict:
    vals = {k: float(r[k]) for k in ("rel_eps", "rel_x", "max_abs_x")}
    finite = all(math.isfinite(v) for v in vals.values())
    return {"step": int(r["step"]), "t": int(r["t"]), **{k: (v if math.isfinite(v) else None) for k, v in vals.items()},
            "finite": finite}


def verify_steps(den, sched: E.Schedule, seed: int, states: list[np.ndarray], steps=None) -> list[dict]:
    """Recompute every (or the given) step from the committed input state; one CFG call per step."""
    steps = range(1, sched.num_steps + 1) if steps is None else steps
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # NaN trajectories are recorded, not fatal
        return [step_row(E.check_step(den, sched, seed, s, states[s - 1], states[s])) for s in steps]


def rows_summary(rows: list[dict]) -> dict:
    vals = [fnum(r["rel_eps"]) for r in rows]
    fin = [v for v in vals if math.isfinite(v)]
    return {"n_steps": len(rows), "n_nonfinite": len(vals) - len(fin),
            "max_rel_eps": max(vals) if vals and len(fin) == len(vals) else None,
            "median_rel_eps": float(np.median(fin)) if fin else None}


def exceed_steps(rows: list[dict], tau: list) -> list[int]:
    """Steps whose rel_eps exceeds tau_s (non-finite rel_eps counts as exceeding, GATE.md section 6)."""
    return [r["step"] for r in rows if fnum(r["rel_eps"]) > fnum(tau[r["step"] - 1])]


# ----------------------------------------------------------------------------------------------
# Statistics used by the runner summaries (W4 owns the final analysis)
# ----------------------------------------------------------------------------------------------
def binom_cdf(k: int, n: int, p: float) -> float:
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
             for i in range(k + 1)]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float | None:
    """One-sided (1 - alpha) Clopper-Pearson upper bound; k = 0 gives 1 - alpha**(1/n)."""
    if n <= 0:
        return None
    if k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if binom_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def bootstrap_median_ci(values, reps: int = 10000, seed: int = 0, level: float = 0.95) -> dict | None:
    v = np.asarray([x for x in values if x is not None and math.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return None
    rng = np.random.default_rng(seed)
    meds = np.median(v[rng.integers(0, v.size, (reps, v.size))], axis=1)
    return {"median": float(np.median(v)), "lo": float(np.quantile(meds, (1 - level) / 2)),
            "hi": float(np.quantile(meds, 1 - (1 - level) / 2)), "n": int(v.size), "reps": reps, "seed": seed}


# ----------------------------------------------------------------------------------------------
# Base class of the E2/E3/E4 runners
# ----------------------------------------------------------------------------------------------
class Experiment:
    name = "exp"

    def __init__(self, root: str, machine: str, mode: str = "real", limit: int | None = None, phase: str = "",
                 threads: int = 4, need_prompts: bool = True, need_gpu: bool = True):
        if machine not in ("A", "B"):
            raise ValueError(f"machine must be A or B, got {machine!r}")
        if mode not in ("real", "dry", "tiny"):
            raise ValueError(mode)
        self.root = os.path.abspath(root)
        self.dir = os.path.join(self.root, self.name)
        self.machine, self.mode, self.limit, self.phase, self.threads = machine, mode, limit, phase, threads
        self.dry = mode != "real"
        self.device = "cuda" if mode == "real" else "cpu"
        os.makedirs(self.dir, exist_ok=True)
        self.log = RunLog(os.path.join(self.dir, "logs"), self.name, machine, phase)
        if mode == "real" and need_gpu:
            self.gpu = check_gpu(machine, self.log)
        elif mode == "real":
            self.gpu = "not used (bookkeeping phase)"
        else:
            self.gpu = f"cpu ({mode} mode)"
            torch.set_num_threads(threads)
            if mode == "dry":
                limit_cpu_affinity(threads)
        self.ranked = load_ranked(self.root) if need_prompts else None
        self._models: dict[str, ModelSet] = {}
        self._cond: dict[str, dict] = {}
        self._vae: dict = {}
        self.code = code_digest()

    # -- models and conditioning ---------------------------------------------------------------
    def models(self, key: str) -> ModelSet:
        if key not in self._models:
            self._models[key] = ModelSet(key, self.mode)
        return self._models[key]

    def rt(self, key: str, cs: E.ComputeSettings) -> E.ComputeSettings:
        return runtime_settings(cs, self.mode, real_dtype=self.models(key).mode == "tiny", threads=self.threads)

    def ensure_cond(self, key: str, prompts) -> dict:
        have = self._cond.setdefault(key, {})
        need = [p for p in dict.fromkeys(list(prompts) + [""]) if p not in have]
        if need:
            t0 = time.time()
            have.update(zip(need, self.models(key).encode(need)))
            self.log.info("conditioning", key=key, n=len(need), secs=time.time() - t0)
        return have

    def load_unet(self, key: str, cs: E.ComputeSettings):
        free_memory()
        if self.mode == "dry":
            wait_for_memory(8.0, self.log)
        t0 = time.time()
        u = E.configure_unet(self.models(key).unet(), self.rt(key, cs))
        self.log.info("unet_loaded", key=key, dtype=self.rt(key, cs).dtype, secs=time.time() - t0)
        return u

    def den(self, key: str, unet, cs: E.ComputeSettings, prompt: str, guidance: float | None = None):
        cond = self._cond[key]
        g = self.models(key).cfg if guidance is None else guidance
        return E.GuidedDenoiser(unet, cond[prompt], cond[""], g, self.rt(key, cs))

    def vae(self, key: str):
        if key not in self._vae:
            self._vae[key] = self.models(key).vae().to(self.device)
        return self._vae[key]

    def decode(self, key: str, latent: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # NaN latents decode to garbage, flagged elsewhere
            return Mo.decode(self.vae(key), latent, self.models(key).scale)

    # -- provenance --------------------------------------------------------------------------------
    def write_env(self, phase: str) -> str:
        path = os.path.join(self.dir, "env", f"{self.machine}__{safe_name(phase)}__{time.strftime('%Y%m%d-%H%M%S')}.json")
        write_json(path, capture_env(self.device, {"experiment": self.name, "phase": phase, "mode": self.mode,
                                                   "machine": self.machine, "gpu_label_check": self.gpu}), indent=1)
        return path

    def traj_meta(self, key: str, role: str, cfg_name: str, cs: E.ComputeSettings, rank, prompt: str, seed: int,
                  split: str | None = None, guidance: float | None = None, extra: dict | None = None) -> dict:
        ms = self.models(key)
        return {"experiment": self.name, "role": role, "split": split, "machine": self.machine, "gpu": self.gpu,
                "mode": self.mode, "model": ms.describe(),
                "config": {"name": cfg_name, "settings": cs.as_dict(), "runtime": self.rt(key, cs).as_dict()},
                "prompt": {"rank": rank, "text": prompt}, "seed": int(seed), "sampler": "euler_a", "eta": 1.0,
                "num_steps": ms.T, "guidance": float(ms.cfg if guidance is None else guidance),
                "shape": list(ms.shape), "timesteps": [c.t for c in ms.schedule().steps],
                "vae_decode": {"dtype": "float32", "device": self.device}, "code_sha256": self.code["combined"],
                **(extra or {})}

    def rel(self, path: str) -> str:
        return os.path.relpath(path, self.root).replace("\\", "/")

    def generate_and_save(self, key: str, path: str, den, seed: int, meta: dict, job: dict, eps_fn=None) -> dict:
        """Generate one trajectory, decode it (fp32 VAE on this machine) and save it with its manifest."""
        ms = self.models(key)
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            st = E.generate(den, ms.schedule(), seed, ms.shape, eps_fn=eps_fn)
        t1 = time.time()
        img = self.decode(key, st[-1])
        t2 = time.time()
        meta = {**meta, "timing": {"generate_s": round(t1 - t0, 4), "decode_s": round(t2 - t1, 4),
                                   "s_per_step": round((t1 - t0) / ms.T, 5)}}
        return save_trajectory(path, st, img, meta, job)


def run_cli(fn) -> int:
    """Map runner exceptions to exit codes for the queue scripts."""
    try:
        fn()
        return 0
    except RefusedError as ex:
        print(f"REFUSED: {ex}", file=sys.stderr, flush=True)
        return EXIT_REFUSED
    except EnvError as ex:
        print(f"ENVIRONMENT: {ex}", file=sys.stderr, flush=True)
        return EXIT_ENV


# ----------------------------------------------------------------------------------------------
# Gate hand-off: is machine A's reference for a model complete (and intact)?
# ----------------------------------------------------------------------------------------------
def gate_reference_ready(gate_out: str, model: str, verify: bool = False) -> tuple[bool, str]:
    pj = os.path.join(gate_out, "prompts.json")
    if not os.path.exists(pj):
        return False, "prompts.json missing"
    n = len(read_json(pj)["prompts"])
    refdir = os.path.join(gate_out, model, "reference")
    for sampler in ("euler_a", "ddim"):
        for i in range(n):
            for ext in (".npy", ".png", ".sha256.json"):  # written in this order; .sha256.json last
                if not os.path.exists(os.path.join(refdir, f"{sampler}_p{i:02d}{ext}")):
                    return False, f"waiting for {sampler}_p{i:02d}{ext}"
    if verify:
        from PIL import Image

        for sampler in ("euler_a", "ddim"):
            for i in range(n):
                base = os.path.join(refdir, f"{sampler}_p{i:02d}")
                rec = read_json(base + ".sha256.json")
                states = np.load(base + ".npy", allow_pickle=False)
                if [latent_digest(s).hex() for s in states] != rec["states"]:
                    return False, f"{base}.npy does not match its digests"
                img = np.asarray(Image.open(base + ".png").convert("RGB"))
                if image_digest(img).hex() != rec["image"]:
                    return False, f"{base}.png does not match its digest"
    return True, f"{2 * n} reference trajectories complete{' and verified' if verify else ''}"


# ----------------------------------------------------------------------------------------------
# Synthetic TSV for the CPU rehearsal (labelled; never used for real runs)
# ----------------------------------------------------------------------------------------------
def make_dry_tsv(path: str, n: int = 520) -> None:
    adjs = ["red", "small", "ancient", "glass", "wooden", "golden", "misty", "tiny"]
    nouns = ["fox", "lighthouse", "teapot", "bicycle", "castle", "owl", "sailboat", "cactus", "robot", "violin"]
    places = ["in fresh snow", "on a rocky island", "on a kitchen table", "in a forest", "at night",
              "under a rainbow", "in a desert"]
    styles = ["photograph", "watercolor", "oil painting", "studio lighting", "isometric illustration"]
    rows, k = [], 0
    for a in adjs:
        for no in nouns:
            for pl in places:
                rows.append(f"a {a} {no} {pl}, {styles[k % len(styles)]}")
                k += 1
    rows = rows[:n]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("Prompt\tCategory\tChallenge\tNote\n")
        for r in rows + rows[:3] + [""]:  # duplicates and an empty prompt exercise the de-duplication
            f.write(f"{r}\tdryrun-synthetic\tnone\tCPU rehearsal only\n")


# ----------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts", help="write <root>/prompts/prompts_ranked.json (idempotent)")
    p.add_argument("--tsv", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--gate-prompts", help="gate prompts.json to cross-check ranks 1-100 against")
    r = sub.add_parser("gate-ref-ready", help="exit 0 when machine A's gate reference for --model is complete")
    r.add_argument("--gate-out", required=True)
    r.add_argument("--model", choices=list(G.MODELS), required=True)
    r.add_argument("--verify", action="store_true", help="also re-hash every reference file")
    e = sub.add_parser("env", help="capture the environment (GPU, driver, CUDA, versions, pip freeze)")
    e.add_argument("--device", default="cuda")
    e.add_argument("--out", required=True)
    d = sub.add_parser("dry-tsv", help="synthetic PartiPrompts-format TSV for the CPU rehearsal")
    d.add_argument("--out", required=True)
    d.add_argument("--n", type=int, default=520)
    sub.add_parser("code-digest", help="print the combined SHA-256 of vgen/*.py, exp/*.py, exp/*.sh (queue check)")
    a = ap.parse_args(argv)

    def go():
        if a.cmd == "code-digest":
            print(code_digest()["combined"])
        elif a.cmd == "prompts":
            path, created, note = write_ranked(a.root, a.tsv, a.gate_prompts)
            rk = read_json(path)
            print(f"{'wrote' if created else 'checked'} {path}: {rk['n_unique']} unique prompts, "
                  f"tsv sha256 {rk['tsv_sha256']}; {note}")
        elif a.cmd == "gate-ref-ready":
            ok, msg = gate_reference_ready(a.gate_out, a.model, a.verify)
            print(msg)
            if not ok:
                raise RefusedError(msg)
        elif a.cmd == "env":
            write_json(a.out, capture_env(a.device), indent=1)
            print(f"wrote {a.out}")
        else:
            make_dry_tsv(a.out, a.n)
            print(f"wrote {a.out} (synthetic, CPU rehearsal only)")

    return run_cli(go)


if __name__ == "__main__":
    sys.exit(main())

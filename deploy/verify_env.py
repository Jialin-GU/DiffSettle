#!/usr/bin/env python3
"""First thing to run on each cloud machine, in GPU mode:

    python deploy/verify_env.py --machine A [--all-dtypes]

Records GPU name, driver, CUDA and package versions; checks the pins; probes the SDPA backends; checks that
this machine's model files are present; times one fp16 SD1.5 UNet CFG step at 512 px and one SDXL step at
1024 px (if the weights are present); records free disk and RAM. Writes env/verify.json.
Settings of the timing mirror the gate's reference R: fp16 UNet, SDPA (AttnProcessor2_0), CFG batched
(batch 2), TF32 off. --all-dtypes adds bf16 and fp32 (TF32 off / on) with the peak GPU memory, which
shows early whether the fp32 settings (B5, B6) fit on this card.
Exit codes: 0 ok; 1 problems (listed under "problems"); 2 no usable GPU (unless --allow-no-gpu).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import download_models as dm  # noqa: E402 - item table (single source of truth); stdlib only

TORCH_PIN, CUDA_WANT = "2.6.0", "12.4"
# Sprint plan 3.1 assumption for an RTX 4090 (s per fp16 CFG step) - context only, not a check.
ASSUMED_4090 = {"sd15": [0.025, 0.035], "sdxl": [0.15, 0.20]}
PACKAGES = ["torch", "diffusers", "transformers", "accelerate", "peft", "huggingface_hub", "safetensors",
            "tokenizers", "numpy", "pillow", "hf-xet", "torchvision", "lpips", "scipy"]


def sh(cmd: list[str], timeout: float = 60) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return 127, repr(e)


def read(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def system_info() -> dict:
    info = {"host": socket.gethostname(), "python": platform.python_version(), "executable": sys.executable,
            "platform": platform.platform(), "cpu_count_os": os.cpu_count()}
    cpu = read("/proc/cpuinfo") or ""
    m = re.search(r"model name\s*:\s*(.+)", cpu)
    info["cpu_model"] = m.group(1) if m else platform.processor()
    q = read("/sys/fs/cgroup/cpu.max")  # cgroup v2: "<quota> <period>"
    if q and q.split()[0] != "max":
        info["cpu_quota_cores"] = round(int(q.split()[0]) / int(q.split()[1]), 2)
    else:
        q1, p1 = read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), read("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if q1 and p1 and int(q1) > 0:
            info["cpu_quota_cores"] = round(int(q1) / int(p1), 2)
    mem = read("/proc/meminfo") or ""
    for key in ("MemTotal", "MemAvailable"):
        m = re.search(rf"{key}:\s*(\d+) kB", mem)
        if m:
            info[f"{key}_gb"] = round(int(m.group(1)) / 2 ** 20, 1)
    lim = read("/sys/fs/cgroup/memory.max") or read("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if lim and lim.isdigit() and int(lim) < 1 << 60:
        info["mem_limit_cgroup_gb"] = round(int(lim) / 2 ** 30, 1)
    rel = read("/etc/os-release") or ""
    m = re.search(r'PRETTY_NAME="?([^"\n]+)', rel)
    info["os"] = m.group(1) if m else None
    return info


def disks() -> dict:
    out = {}
    for p in ("/", "/root/autodl-tmp", "/root/autodl-fs", PROJECT):
        if os.path.isdir(p):
            u = shutil.disk_usage(p)
            out[p] = {"total_gb": round(u.total / 1e9, 1), "free_gb": round(u.free / 1e9, 1)}
    return out


def versions() -> dict:
    import importlib.metadata as md

    out = {}
    for n in PACKAGES:
        try:
            out[n] = md.version(n)
        except md.PackageNotFoundError:
            out[n] = None
    return out


def pin_problems(vers: dict) -> list[str]:
    bad = []
    if not (vers.get("torch") or "").startswith(TORCH_PIN):
        bad.append(f"torch {vers.get('torch')} != {TORCH_PIN}")
    files = ["requirements-cloud.txt"] + (["requirements-lpips.txt"] if vers.get("lpips") else [])
    for fn in files:
        with open(os.path.join(HERE, fn), encoding="utf-8") as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if "==" in line:
                    name, want = (x.strip() for x in line.split("==", 1))
                    got = vers.get(name, "not checked")
                    if got == "not checked":
                        import importlib.metadata as md
                        try:
                            got = md.version(name)
                        except md.PackageNotFoundError:
                            got = None
                    if got != want:
                        bad.append(f"{name} {got} != pinned {want}")
    return bad


def nvidia_smi() -> dict:
    rc, out = sh(["nvidia-smi"])
    info = {"available": rc == 0}
    if rc != 0:
        return info
    m = re.search(r"Driver Version:\s*([\d.]+)", out)
    info["driver"] = m.group(1) if m else None
    m = re.search(r"CUDA Version:\s*([\d.]+)", out)
    info["max_cuda_of_driver"] = m.group(1) if m else None
    rc, q = sh(["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,compute_cap,power.limit,clocks.max.sm",
                "--format=csv,noheader"])
    if rc != 0:
        rc, q = sh(["nvidia-smi", "--query-gpu=index,name,uuid,memory.total", "--format=csv,noheader"])
    info["gpus_csv"] = q.splitlines() if rc == 0 else q
    return info


def cuda_info(torch) -> dict:
    t = {"torch": torch.__version__, "cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
    try:
        t["cudnn"] = torch.backends.cudnn.version()
    except Exception as e:  # noqa: BLE001
        t["cudnn"] = repr(e)
    if t["cuda_available"]:
        t["devices"] = []
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            t["devices"].append({"index": i, "name": p.name, "capability": f"{p.major}.{p.minor}",
                                 "memory_gb": round(p.total_memory / 2 ** 30, 2),
                                 "multiprocessors": p.multi_processor_count})
    return t


def sdpa_probe(torch) -> dict:
    """Which scaled-dot-product-attention backends run here (B1 = math, B3 = memory-efficient)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    F = torch.nn.functional
    backends = {n: getattr(SDPBackend, n) for n in ("MATH", "EFFICIENT_ATTENTION", "FLASH_ATTENTION",
                                                     "CUDNN_ATTENTION") if hasattr(SDPBackend, n)}
    out = {}
    for dt_name, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16), ("fp32", torch.float32)):
        for hd in (40, 64, 80, 160):  # SD1.5 uses 40/80/160, SDXL 64
            q = torch.randn(2, 8, 1024, hd, device="cuda", dtype=dt)
            for name, be in backends.items():
                key = f"{name}/{dt_name}/d{hd}"
                try:
                    with sdpa_kernel(be):
                        F.scaled_dot_product_attention(q, q, q)
                    torch.cuda.synchronize()
                    out[key] = "ok"
                except Exception as e:  # noqa: BLE001
                    out[key] = "unsupported: " + str(e).splitlines()[0][:100]
    return out


def model_presence(machine: str, hf_home: str) -> dict:
    plan = dm.load_plan(dm.DEFAULT_PLAN)
    sizes = {(p["key"], f["file"]): f["size"] for p in (plan or {}).get("items", []) for f in p["files"]}
    hub = os.path.join(hf_home, "hub")
    out = {"hf_home": hf_home, "items": {}, "missing": []}
    for it in dm.ITEMS:
        if machine not in it["machines"]:
            continue
        bad = []
        for fn in it["files"]:
            p = dm.cache_file(hub, it["repo"], it["revision"], fn)
            want = sizes.get((it["key"], fn))
            if not os.path.isfile(p):
                bad.append(f"{fn}: missing")
            elif want is not None and os.path.getsize(p) != want:
                bad.append(f"{fn}: size {os.path.getsize(p)} != {want}")
        out["items"][it["key"]] = "ok" if not bad else bad
        out["missing"] += [f"{it['key']}/{b}" for b in bad]
    man = dm.load_plan(os.path.join(hf_home, "models_manifest.json"))
    if man:
        out["store_manifest"] = {"written": man.get("written"), "all_verified": man.get("all_verified"),
                                 "files": len(man.get("files", []))}
    return out


def lora_offline_check(hf_home: str) -> dict:
    """exp/gate_run.py loads the LCM-LoRA without weight_name; diffusers 0.36 refuses that offline."""
    out = {}
    it = next(i for i in dm.ITEMS if i["key"] == "sd15_lcm_lora")
    if not os.path.isfile(dm.cache_file(os.path.join(hf_home, "hub"), it["repo"], it["revision"], it["files"][0])):
        return {"skipped": "LCM-LoRA not on this machine"}
    from diffusers import StableDiffusionPipeline

    for label, kw in (("without_weight_name", {}), ("with_weight_name", {"weight_name": it["files"][0]})):
        try:
            StableDiffusionPipeline.lora_state_dict(it["repo"], revision=it["revision"], **kw)
            out[label] = "ok"
        except Exception as e:  # noqa: BLE001
            out[label] = f"fails: {type(e).__name__}: {str(e).splitlines()[0][:160]}"
    src = read(os.path.join(PROJECT, "exp", "gate_run.py")) or ""
    calls = re.findall(r"\bload_lora_weights\(([^)]*)\)", src)  # \b: do not match unload_lora_weights()
    out["gate_run_calls_without_weight_name"] = sum("weight_name" not in c for c in calls)
    return out


def lpips_check(torch_home: str) -> str:
    try:
        import lpips  # noqa: F401
    except ImportError:
        return "not installed (optional; setup_env.sh --with-lpips)"
    spec = dm.EXTRAS["lpips"]
    p = os.path.join(torch_home, *spec["dest"].split("/"))
    if not os.path.isfile(p):
        return f"installed, but backbone weights missing at {p} (download_models.sh --extras lpips)"
    try:
        import lpips as _l
        import torch

        net = _l.LPIPS(net="alex", verbose=False)
        x = torch.zeros(1, 3, 64, 64)
        float(net(x, x))
        return "ok"
    except Exception as e:  # noqa: BLE001
        return f"fails: {type(e).__name__}: {e}"


def time_unet(torch, unet, label: str, dtype, tf32: bool, res: int, ctx_dim: int, sdxl: bool, steps: int,
              warmup: int) -> dict:
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    rec = {"setting": label, "res_px": res, "batch": 2, "tf32": tf32}
    try:
        unet.to("cuda", dtype)
        g = torch.Generator(device="cuda").manual_seed(0)
        x = torch.randn(2, 4, res // 8, res // 8, device="cuda", dtype=dtype, generator=g)
        ctx = torch.randn(2, 77, ctx_dim, device="cuda", dtype=dtype, generator=g)
        kw = {}
        if sdxl:
            kw["added_cond_kwargs"] = {
                "text_embeds": torch.randn(2, 1280, device="cuda", dtype=dtype, generator=g),
                "time_ids": torch.tensor([[res, res, 0, 0, res, res]] * 2, device="cuda", dtype=dtype)}
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        with torch.no_grad():
            for i in range(warmup + steps):
                t0 = time.perf_counter()
                out = unet(x, 500, encoder_hidden_states=ctx, **kw).sample
                torch.cuda.synchronize()
                if i >= warmup:
                    times.append(time.perf_counter() - t0)
        rec.update(median_s=round(statistics.median(times), 5), min_s=round(min(times), 5),
                   mean_s=round(statistics.fmean(times), 5), n=len(times),
                   peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                   finite=bool(torch.isfinite(out).all().item()))
    except torch.cuda.OutOfMemoryError:
        rec["result"] = "OOM"
    except Exception as e:  # noqa: BLE001
        rec["result"] = f"error: {type(e).__name__}: {str(e).splitlines()[0][:160]}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.empty_cache()
    return rec


def timings(torch, hf_home: str, all_dtypes: bool, steps: int, warmup: int) -> dict:
    from diffusers import UNet2DConditionModel
    from diffusers.models.attention_processor import AttnProcessor2_0

    hub = os.path.join(hf_home, "hub")
    cases = [("sd15", "sd15_base", None, "unet/diffusion_pytorch_model.safetensors", 512, 768, False),
             ("sdxl", "sdxl_base", "fp16", "unet/diffusion_pytorch_model.fp16.safetensors", 1024, 2048, True)]
    settings = [("fp16 (R)", torch.float16, False)]
    if all_dtypes:
        settings += [("bf16 (B4)", torch.bfloat16, False), ("fp32 TF32 off (B5)", torch.float32, False),
                     ("fp32 TF32 on (B6)", torch.float32, True)]
    out = {}
    for name, key, variant, wfile, res, ctx, sdxl in cases:
        it = next(i for i in dm.ITEMS if i["key"] == key)
        if not os.path.isfile(dm.cache_file(hub, it["repo"], it["revision"], wfile)):
            out[name] = {"skipped": "weights not present"}
            continue
        t0 = time.perf_counter()
        # Same call as exp/gate_run.py Hub.unet(): pinned revision, fp32 load, cast later.
        unet = UNet2DConditionModel.from_pretrained(it["repo"], subfolder="unet", revision=it["revision"],
                                                    variant=variant, torch_dtype=torch.float32).eval()
        unet.set_attn_processor(AttnProcessor2_0())
        load_s = round(time.perf_counter() - t0, 1)
        rows = [time_unet(torch, unet, lab, dt, tf32, res, ctx, sdxl, steps, warmup) for lab, dt, tf32 in settings]
        out[name] = {"repo": it["repo"], "revision": it["revision"], "load_seconds_cpu": load_s, "runs": rows,
                     "assumed_rtx4090_fp16_s": ASSUMED_4090[name]}
        del unet
        torch.cuda.empty_cache()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--machine", choices=["A", "B"], default=os.environ.get("VGEN_MACHINE") or None)
    ap.add_argument("--out", default=os.path.join(os.environ.get("VGEN_ROOT", PROJECT), "env", "verify.json"))
    ap.add_argument("--hf-home", default=os.environ.get("HF_HOME") or dm.DEFAULT_HF_HOME)
    ap.add_argument("--torch-home", default=os.environ.get("TORCH_HOME") or dm.DEFAULT_TORCH_HOME)
    ap.add_argument("--all-dtypes", action="store_true", help="also time bf16 and fp32 (TF32 off/on)")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--skip-timing", action="store_true")
    ap.add_argument("--allow-no-gpu", action="store_true", help="exit 0 without a GPU (checks only)")
    ap.add_argument("--allow-missing-models", action="store_true")
    args = ap.parse_args(argv)
    os.environ["HF_HOME"] = args.hf_home
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never download here
    t_start = time.time()
    rep = {"written_by": "deploy/verify_env.py", "machine": args.machine, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "env": {k: os.environ.get(k) for k in ("HF_HOME", "HF_HUB_OFFLINE", "TORCH_HOME", "VGEN_ROOT", "VGEN_VENV",
                                                 "VGEN_CLIP_PATH", "CUDA_VISIBLE_DEVICES")}}
    problems, warnings = [], []
    rep["system"] = system_info()
    rep["disk"] = disks()
    rep["packages"] = vers = versions()
    problems += pin_problems(vers)
    rep["nvidia_smi"] = nvidia_smi()
    import torch

    rep["cuda"] = cu = cuda_info(torch)
    if cu["cuda"] != CUDA_WANT:
        problems.append(f"torch.version.cuda is {cu['cuda']}, expected {CUDA_WANT}")
    gpu = cu["cuda_available"]
    if args.machine:
        rep["models"] = mp = model_presence(args.machine, args.hf_home)
        if mp["missing"] and not args.allow_missing_models:
            problems.append(f"{len(mp['missing'])} model file(s) missing or wrong size, e.g. {mp['missing'][:3]}")
    else:
        warnings.append("no --machine given: model presence not checked")
    if args.machine == "A" or (args.machine is None):
        rep["lora_offline"] = lo = lora_offline_check(args.hf_home)
        if lo.get("gate_run_calls_without_weight_name") and os.environ.get("HF_HUB_OFFLINE") == "1" \
                and str(lo.get("without_weight_name", "")).startswith("fails"):
            problems.append("exp/gate_run.py calls load_lora_weights() without weight_name; under HF_HUB_OFFLINE=1 "
                            "diffusers raises ValueError (the gate's LCM-LoRA step would fail). Fix: pass "
                            "weight_name='pytorch_lora_weights.safetensors'")
        rep["clip_path"] = os.environ.get("VGEN_CLIP_PATH") or "not set (E4 CLIP = not available)"
    rep["lpips"] = lpips_check(args.torch_home)
    if gpu:
        rep["sdpa_backends"] = sdpa_probe(torch)
        if not args.skip_timing:
            rep["timing"] = timings(torch, args.hf_home, args.all_dtypes, args.steps, args.warmup)
            for name, t in rep["timing"].items():
                for r in t.get("runs", []):
                    if "result" in r and r["result"] != "OOM":
                        problems.append(f"timing {name} {r['setting']}: {r['result']}")
                    elif r.get("result") == "OOM":
                        warnings.append(f"timing {name} {r['setting']}: OOM on this card")
                    elif not r.get("finite", True):
                        problems.append(f"timing {name} {r['setting']}: non-finite UNet output")
    else:
        warnings.append("no CUDA device visible (AutoDL no-GPU mode?)")
    rep["problems"], rep["warnings"] = problems, warnings
    rep["seconds"] = round(time.time() - t_start, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rep, f, indent=1)

    print(f"host {rep['system']['host']}  machine {args.machine}  python {rep['system']['python']}")
    print(f"torch {cu['torch']}  cuda {cu['cuda']}  cudnn {cu.get('cudnn')}  driver {rep['nvidia_smi'].get('driver')}"
          f" (driver max CUDA {rep['nvidia_smi'].get('max_cuda_of_driver')})")
    for d in cu.get("devices", []):
        print(f"gpu {d['index']}: {d['name']}  cc {d['capability']}  {d['memory_gb']} GiB")
    print("packages: " + ", ".join(f"{k} {v}" for k, v in vers.items() if v))
    print(f"RAM {rep['system'].get('MemTotal_gb')} GB (available {rep['system'].get('MemAvailable_gb')}), "
          f"cpu quota {rep['system'].get('cpu_quota_cores', 'n/a')}")
    for p, d in rep["disk"].items():
        print(f"disk {p}: {d['free_gb']} GB free of {d['total_gb']}")
    for name, t in rep.get("timing", {}).items():
        if "skipped" in t:
            print(f"timing {name}: skipped ({t['skipped']})")
            continue
        for r in t["runs"]:
            res = r.get("result") or f"median {r['median_s'] * 1000:.1f} ms/CFG step, peak {r['peak_mem_gb']} GiB"
            print(f"timing {name} {r['res_px']}px {r['setting']}: {res}")
        print(f"   (sprint-plan assumption for an RTX 4090, fp16: {t['assumed_rtx4090_fp16_s']} s)")
    for w in warnings:
        print("WARNING: " + w)
    for p in problems:
        print("PROBLEM: " + p)
    print(f"wrote {args.out}")
    if not gpu and not args.allow_no_gpu:
        return 2
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

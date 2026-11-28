#!/usr/bin/env python3
"""Download and verify the pinned model files for the VGEN cloud runs (AutoDL).

Dry run, metadata only (no weights; standard library only; fine on the local PC):
    python deploy/download_models.py --dry-run --plan-out deploy/models_plan.json
On the cloud (normally through deploy/download_models.sh, which switches the academic acceleration on/off):
    python deploy/download_models.py --machine A               # everything machine A needs
    python deploy/download_models.py --machine B --verify-only  # B reads the shared file storage

Files go into the standard Hugging Face cache under $HF_HOME (default /root/autodl-fs/hf), so that
`from_pretrained(repo, revision=<pinned sha>)` finds them with HF_HUB_OFFLINE=1. Each LFS file is checked
against the SHA-256 in the Hugging Face API metadata, each small file against its git blob SHA-1. Expected
hashes come from huggingface.co (never from a mirror) or from deploy/models_plan.json written by the dry run.
Results: $HF_HOME/models_manifest.json (whole store) and <project>/env/models_manifest.json (this run).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import fnmatch
import glob
import hashlib
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
DEFAULT_PLAN = os.path.join(HERE, "models_plan.json")
DEFAULT_HF_HOME = "/root/autodl-fs/hf"
DEFAULT_TORCH_HOME = "/root/autodl-fs/torch"
META_ENDPOINT = "https://huggingface.co"
USER_AGENT = "vgen-deploy/1.0"

_TOK = ["merges.txt", "special_tokens_map.json", "tokenizer_config.json", "vocab.json"]


def _tok(folder: str) -> list[str]:
    return [f"{folder}/{f}" for f in _TOK]


# Repos and revisions: GATE.md sections 3-4 (= exp/gate_run.py MODELS) and PREREG_ADDENDUM E4 (CLIP).
# File subsets: what exp/gate_run.py loads (UNet/VAE variants, text encoders, the LCM pipeline's
# components with safety_checker=None) - see docs/CLOUD_SETUP.md section 3.
ITEMS = [
    dict(key="sd15_base", repo="stable-diffusion-v1-5/stable-diffusion-v1-5",
         revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14", machines=("A", "B"),
         use="SD1.5 base: gate, E2, E3, E4 (unet fp32, text_encoder, vae)", check_hub_encode=True,
         files=["model_index.json", "scheduler/scheduler_config.json", "feature_extractor/preprocessor_config.json",
                *_tok("tokenizer"), "text_encoder/config.json", "text_encoder/model.safetensors",
                "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
                "vae/config.json", "vae/diffusion_pytorch_model.safetensors"]),
    dict(key="sdxl_base", repo="stabilityai/stable-diffusion-xl-base-1.0",
         revision="462165984030d82259a11f4367a4eed129e94a7b", machines=("A", "B"),
         use="SDXL base: gate, E2 (unet / two text encoders / vae, fp16 files)", check_hub_encode=True,
         files=["model_index.json", "scheduler/scheduler_config.json", *_tok("tokenizer"), *_tok("tokenizer_2"),
                "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
                "text_encoder_2/config.json", "text_encoder_2/model.fp16.safetensors",
                "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
                "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors"]),
    dict(key="sd15_swap_s1", repo="Lykon/dreamshaper-8", revision="a7e52b98680b1ba8ff7bce97c7f9f2e2e5337917",
         machines=("A",), use="gate swap S1 (SD1.5), unet fp16",
         files=["unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors"]),
    dict(key="sd15_swap_s2", repo="SG161222/Realistic_Vision_V5.1_noVAE",
         revision="1e9f017a7b1eaefb63a1900ea6c5953d2739fd21", machines=("A",),
         use="gate swap S2 (SD1.5), unet fp32",
         files=["unet/config.json", "unet/diffusion_pytorch_model.safetensors"]),
    dict(key="sdxl_swap_s1", repo="SG161222/RealVisXL_V4.0", revision="26dfe44930964cd70d0a817b6d1cc945c130e38d",
         machines=("A",), use="gate swap S1 (SDXL), unet fp16",
         files=["unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors"]),
    dict(key="sdxl_swap_s2", repo="Lykon/dreamshaper-xl-1-0", revision="41e6644752a8c9aa63930e6043c4fd83c7708420",
         machines=("A",), use="gate swap S2 (SDXL), unet fp16",
         files=["unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors"]),
    dict(key="sd15_lcm_lora", repo="latent-consistency/lcm-lora-sdv1-5",
         revision="cf2fced511dbe7e26c8d1d397e728fbab875db4b", machines=("A",), use="gate LCM-LoRA (SD1.5)",
         files=["pytorch_lora_weights.safetensors"]),
    dict(key="sdxl_lcm_lora", repo="latent-consistency/lcm-lora-sdxl",
         revision="a18548dd4956b174ec5b0d78d340c8dae0a129cd", machines=("A",), use="gate LCM-LoRA (SDXL)",
         files=["pytorch_lora_weights.safetensors"]),
    dict(key="sd15_distilled", repo="nota-ai/bk-sdm-small", revision="572238db7ed3a10858900803f3fc8cca53e893e0",
         machines=("A",), use="gate distilled (SD1.5), unet fp16",
         files=["unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors"]),
    dict(key="sdxl_distilled", repo="segmind/SSD-1B", revision="60987f37e94cd59c36b1cba832b9f97b57395a10",
         machines=("A",), use="gate distilled (SDXL), unet fp16",
         files=["unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors"]),
    # Pinned 2026-11-21: current main of openai/clip-vit-large-patch14 (last modified 2023-09-15).
    dict(key="clip_l14", repo="openai/clip-vit-large-patch14", revision="32bd64288804d66eefd0ccbe215aa642df71cc41",
         machines=("A",), use="E4 CLIP ViT-L/14 similarity (VGEN_CLIP_PATH)",
         files=["config.json", "model.safetensors", "preprocessor_config.json", "merges.txt", "vocab.json",
                "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]),
]

# Optional, opt-in (--extras lpips): the torchvision AlexNet backbone that lpips.LPIPS(net="alex") loads.
# The file name carries the first 8 hex digits of its SHA-256 (torchvision convention).
EXTRAS = {
    "lpips": dict(url="https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
                  dest="hub/checkpoints/alexnet-owt-7be5be79.pth", sha256_prefix="7be5be79",
                  use="LPIPS(net='alex') backbone for E4 (optional); from download.pytorch.org, not Hugging Face"),
}

# exp/gate_run.py Hub.encode() calls snapshot_download with these patterns. Online, that would fetch every
# matching file (ONNX, Flax, OpenVINO, .bin ...); offline it returns the snapshot folder. Reported in the plan.
HUB_ENCODE_PATTERNS = ["tokenizer*/*", "text_encoder*/*", "model_index.json"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def gb(n: int) -> str:
    return f"{n / 1e9:.2f} GB ({n / 2 ** 30:.2f} GiB)"


# ------------------------------------------------------------------------------------------------
# Metadata (urllib only, honours http_proxy/https_proxy)
# ------------------------------------------------------------------------------------------------
def http_json(url: str, timeout: float = 60, retries: int = 4):
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                raise
            last = e
        except (urllib.error.URLError, OSError, ValueError) as e:  # TLS resets and timeouts land here
            last = e
        time.sleep(3 * (k + 1))
    raise RuntimeError(f"metadata request failed after {retries} tries: {url}: {last}")


def http_head_size(url: str, timeout: float = 60, retries: int = 3):
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                n = r.headers.get("Content-Length")
                return int(n) if n else None
        except (urllib.error.URLError, OSError, ValueError) as e:
            last = e
            time.sleep(3 * (k + 1))
    log(f"HEAD failed for {url}: {last}")
    return None


def repo_files(endpoint: str, repo: str, revision: str) -> dict:
    """All files of a repo at a commit: {path: {size, lfs, sha256, blob_id}}."""
    url = (f"{endpoint.rstrip('/')}/api/models/{urllib.parse.quote(repo, safe='/')}/revision/"
           f"{urllib.parse.quote(revision)}?blobs=true")
    d = http_json(url)
    if d.get("sha") != revision:
        raise RuntimeError(f"{repo}: API answered commit {d.get('sha')} for revision {revision}")
    out = {}
    for s in d.get("siblings", []):
        lfs = s.get("lfs") or {}
        size = s.get("size") if s.get("size") is not None else lfs.get("size")
        out[s["rfilename"]] = {"size": size, "lfs": bool(lfs), "sha256": lfs.get("sha256"), "blob_id": s.get("blobId")}
    return out


def build_plan(endpoint: str, items: list[dict], with_notes: bool = True) -> dict:
    plan_items, notes = [], {}
    for it in items:
        log(f"metadata {it['repo']}@{it['revision'][:12]}")
        allf = repo_files(endpoint, it["repo"], it["revision"])
        missing = [f for f in it["files"] if f not in allf]
        if missing:
            raise SystemExit(f"{it['repo']}@{it['revision']}: listed files not in the repo: {missing}")
        files = [{"file": f, **allf[f]} for f in it["files"]]
        plan_items.append({k: (list(v) if isinstance(v, tuple) else v) for k, v in it.items()
                           if k not in ("files", "check_hub_encode")}
                          | {"files": files, "bytes": sum(x["size"] for x in files)})
        if with_notes and it.get("check_hub_encode"):
            hit = [f for f in allf if any(fnmatch.fnmatch(f, p) for p in HUB_ENCODE_PATTERNS)]
            extra = [f for f in hit if f not in it["files"]]
            notes[it["key"]] = {"patterns": HUB_ENCODE_PATTERNS, "files_matched": len(hit),
                                "extra_files_beyond_subset": len(extra),
                                "extra_bytes_beyond_subset": sum(allf[f]["size"] for f in extra)}
    return {"items": plan_items, "notes": notes}


def totals(plan_items: list[dict]) -> dict:
    out = {}
    for m in ("A", "B"):
        sel = [p for p in plan_items if m in p["machines"]]
        n = sum(p["bytes"] for p in sel)
        out[m] = {"items": [p["key"] for p in sel], "files": sum(len(p["files"]) for p in sel), "bytes": n,
                  "gb": round(n / 1e9, 3), "gib": round(n / 2 ** 30, 3)}
    n = sum(p["bytes"] for p in plan_items)
    out["union"] = {"files": sum(len(p["files"]) for p in plan_items), "bytes": n, "gb": round(n / 1e9, 3),
                    "gib": round(n / 2 ** 30, 3),
                    "note": "one copy in the shared file storage if /root/autodl-fs is shared by A and B"}
    return out


def load_plan(path: str | None):
    if not path or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------------------------------------
# Hashing and cache layout
# ------------------------------------------------------------------------------------------------
def file_sha256(path: str, chunk: int = 1 << 23) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def git_blob_sha1(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1(b"blob %d\0" % os.path.getsize(path))
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def cache_file(hub_cache: str, repo: str, revision: str, file: str) -> str:
    return os.path.join(hub_cache, "models--" + repo.replace("/", "--"), "snapshots", revision, *file.split("/"))


def check_file(path: str, f: dict, quick: bool) -> tuple[str, str | None]:
    """-> (status, sha256): status in ok / present / missing / size / mismatch."""
    if not os.path.isfile(path):
        return "missing", None
    if os.path.getsize(path) != f["size"]:
        return "size", None
    if quick:
        return "present", None
    sha = file_sha256(path)
    if f["lfs"]:
        return ("ok" if sha == f["sha256"] else "mismatch"), sha
    return ("ok" if git_blob_sha1(path) == f["blob_id"] else "mismatch"), sha


# ------------------------------------------------------------------------------------------------
# Expected metadata for a real run: live API (huggingface.co) and/or the plan from the dry run
# ------------------------------------------------------------------------------------------------
def expected(items: list[dict], args) -> tuple[dict, str]:
    plan = load_plan(args.plan)
    plan_map = {}
    if plan:
        for p in plan["items"]:
            plan_map[p["key"]] = p
        stale = [it["key"] for it in items if it["key"] in plan_map and
                 (plan_map[it["key"]]["revision"] != it["revision"] or
                  [x["file"] for x in plan_map[it["key"]]["files"]] != it["files"])]
        if stale:
            log(f"WARNING: {args.plan} does not match the pinned table for {stale}; ignoring the plan for them")
            for k in stale:
                plan_map.pop(k, None)
    live = None
    source = args.meta_source
    if source == "auto" and os.environ.get("HF_ENDPOINT") and plan_map:
        source = "plan"
        log("HF_ENDPOINT is set (mirror): expected hashes come from the plan, not from the mirror")
    if source in ("auto", "live"):
        try:
            live = {it["key"]: build_plan(args.meta_endpoint, [it], with_notes=False)["items"][0] for it in items}
        except Exception as e:  # noqa: BLE001
            if source == "live":
                raise SystemExit(f"cannot read metadata from {args.meta_endpoint}: {e}")
            log(f"WARNING: metadata from {args.meta_endpoint} unavailable ({e}); using {args.plan}")
    out = {}
    for it in items:
        lv, pv = (live or {}).get(it["key"]), plan_map.get(it["key"])
        if lv and pv:
            a = [(x["file"], x["size"], x["sha256"], x["blob_id"]) for x in lv["files"]]
            b = [(x["file"], x["size"], x["sha256"], x["blob_id"]) for x in pv["files"]]
            if a != b:
                raise SystemExit(f"{it['key']}: live metadata differs from {args.plan}; pinned commits are immutable, "
                                 "so stop and investigate (regenerate the plan only if you know why)")
        if not (lv or pv):
            raise SystemExit(f"{it['key']}: no metadata (no network and no plan entry)")
        out[it["key"]] = (lv or pv)["files"]
    src = "live+plan" if live and plan_map else ("live" if live else "plan")
    return out, src


# ------------------------------------------------------------------------------------------------
# Real run
# ------------------------------------------------------------------------------------------------
class Progress:
    def __init__(self, total: int, hub_cache: str, repos: list[str]):
        self.total, self.done, self.lock = total, 0, threading.Lock()
        self.dirs = [os.path.join(hub_cache, "models--" + r.replace("/", "--"), "blobs") for r in repos]
        self.stop = threading.Event()
        self.t0 = time.time()

    def add(self, n: int) -> None:
        with self.lock:
            self.done += n

    def partial(self) -> int:
        n = 0
        for d in self.dirs:
            for p in glob.glob(os.path.join(d, "*.incomplete")):
                try:
                    n += os.path.getsize(p)
                except OSError:
                    pass
        return n

    def run(self, every: float) -> None:
        while not self.stop.wait(every):
            cur = self.done + self.partial()
            rate = cur / max(time.time() - self.t0, 1e-6)
            pct = 100 * cur / self.total if self.total else 100
            log(f"[progress] {cur / 1e9:.2f} / {self.total / 1e9:.2f} GB ({pct:.0f}%), {rate / 1e6:.1f} MB/s")


def fetch_extra(name: str, spec: dict, torch_home: str, verify_only: bool, retries: int) -> dict:
    dest = os.path.join(torch_home, *spec["dest"].split("/"))
    ent = {"extra": name, "url": spec["url"], "path": dest, "sha256_prefix": spec["sha256_prefix"]}
    if os.path.isfile(dest):
        sha = file_sha256(dest)
        ent.update(sha256=sha, size=os.path.getsize(dest), verified=sha.startswith(spec["sha256_prefix"]),
                   status="ok" if sha.startswith(spec["sha256_prefix"]) else "mismatch")
        return ent
    if verify_only:
        return ent | {"verified": False, "status": "missing"}
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for attempt in range(1, retries + 1):
        for use_proxy in (True, False):  # the proxy may only cover GitHub / Hugging Face
            try:
                opener = urllib.request.build_opener() if use_proxy else \
                    urllib.request.build_opener(urllib.request.ProxyHandler({}))
                req = urllib.request.Request(spec["url"], headers={"User-Agent": USER_AGENT})
                with opener.open(req, timeout=120) as r, open(dest + ".part", "wb") as f:
                    while block := r.read(1 << 20):
                        f.write(block)
                sha = file_sha256(dest + ".part")
                if not sha.startswith(spec["sha256_prefix"]):
                    os.remove(dest + ".part")
                    return ent | {"verified": False, "status": "mismatch", "sha256": sha}
                os.replace(dest + ".part", dest)
                return ent | {"verified": True, "status": "ok", "sha256": sha, "size": os.path.getsize(dest)}
            except (urllib.error.URLError, OSError) as e:
                log(f"{name}: attempt {attempt} ({'proxy' if use_proxy else 'direct'}) failed: {e}")
        time.sleep(15 * attempt)
    return ent | {"verified": False, "status": "error"}


def run_real(args, items: list[dict]) -> int:
    hf_home = os.path.abspath(args.hf_home)
    hub_cache = os.path.join(hf_home, "hub")
    os.environ["HF_HOME"] = hf_home
    os.environ["HF_HUB_OFFLINE"] = "0"  # this script is the one place that downloads
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"  # our own [progress] lines instead
    if not args.xet:
        os.environ["HF_HUB_DISABLE_XET"] = "1"  # plain HTTPS: most predictable through the proxy
    exp, meta_src = expected(items, args)
    mode = "verify-only" + ("-quick" if args.quick else "") if args.verify_only else "download"
    log(f"mode {mode}; HF_HOME {hf_home}; endpoint {os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}; "
        f"expected hashes from {meta_src}")
    tasks = [(it, f) for it in items for f in exp[it["key"]]]
    need = sum(f["size"] for _, f in tasks)
    log(f"{len(tasks)} files, {gb(need)} for items {[it['key'] for it in items]}")
    if not args.verify_only:
        os.makedirs(hub_cache, exist_ok=True)
        st = os.statvfs(hub_cache) if hasattr(os, "statvfs") else None
        if st and st.f_bavail * st.f_frsize < need * 1.05:
            log(f"WARNING: only {gb(st.f_bavail * st.f_frsize)} free at {hub_cache}")
        from huggingface_hub import hf_hub_download  # noqa: F401 - fail early if missing
    prog = Progress(need, hub_cache, sorted({it["repo"] for it in items}))
    mon = threading.Thread(target=prog.run, args=(args.progress_secs,), daemon=True)
    mon.start()

    def work(task):
        it, f = task
        path = cache_file(hub_cache, it["repo"], it["revision"], f["file"])
        ent = {"key": it["key"], "repo": it["repo"], "revision": it["revision"], "file": f["file"], "size": f["size"],
               "lfs": f["lfs"], "check": "sha256" if f["lfs"] else "git-blob-sha1",
               "expected": f["sha256"] if f["lfs"] else f["blob_id"], "path": path}
        status, sha = check_file(path, f, args.verify_only and args.quick)
        forced = False
        if status in ("ok", "present"):
            prog.add(f["size"])
        elif not args.verify_only:
            from huggingface_hub import hf_hub_download
            attempt = 0
            while True:
                attempt += 1
                try:
                    hf_hub_download(repo_id=it["repo"], filename=f["file"], revision=it["revision"],
                                    cache_dir=hub_cache, force_download=status in ("size", "mismatch") or forced)
                    status, sha = check_file(path, f, False)
                    if status == "mismatch" and not forced:
                        log(f"hash mismatch after download, downloading once more: {it['repo']}/{f['file']}")
                        forced = True
                        continue
                    break
                except Exception as e:  # noqa: BLE001
                    fatal = type(e).__name__ in ("EntryNotFoundError", "RevisionNotFoundError",
                                                 "RepositoryNotFoundError", "GatedRepoError")
                    log(f"{it['repo']}/{f['file']}: attempt {attempt} failed: {type(e).__name__}: {e}")
                    if fatal or attempt >= args.retries:
                        status = "error"
                        ent["error"] = f"{type(e).__name__}: {e}"
                        break
                    time.sleep(min(15 * 2 ** (attempt - 1), 300))
            if status == "ok":
                prog.add(f["size"])
        ent.update(sha256=sha, status=status, verified=status == "ok",
                   checked_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        log(f"{status:8s} {it['repo']}/{f['file']} ({f['size'] / 1e6:.1f} MB)")
        return ent

    order = sorted(tasks, key=lambda t: -t[1]["size"])  # big files first
    entries = []
    try:
        with cf.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            for ent in pool.map(work, order):
                entries.append(ent)
    finally:
        prog.stop.set()
    extras = []
    for name in args.extras:
        extras.append(fetch_extra(name, EXTRAS[name], os.path.abspath(args.torch_home), args.verify_only, args.retries))
        log(f"extra {name}: {extras[-1]['status']}")

    ok_states = ("ok", "present") if (args.verify_only and args.quick) else ("ok",)
    bad = [e for e in entries if e["status"] not in ok_states] + [e for e in extras if not e.get("verified")]
    header = {"schema": 1, "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "written_by": "deploy/download_models.py",
              "host": socket.gethostname(), "machine": args.machine, "mode": mode, "hf_home": hf_home,
              "endpoint": os.environ.get("HF_ENDPOINT", "https://huggingface.co"), "expected_from": meta_src,
              "items": [it["key"] for it in items], "all_verified": not bad}
    try:
        import huggingface_hub
        header["huggingface_hub"] = huggingface_hub.__version__
    except ImportError:
        pass
    write_manifests(args, header, entries, extras)
    if bad:
        log(f"PROBLEMS: {len(bad)} file(s) not verified: " +
            ", ".join(f"{e.get('repo', e.get('extra'))}/{e.get('file', '')}={e['status']}" for e in bad[:10]))
        return 1
    log(f"all {len(entries)} files verified" + (" (size only)" if args.verify_only and args.quick else ""))
    return 0


def write_manifests(args, header: dict, entries: list[dict], extras: list[dict]) -> None:
    def dump(path, data):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=1)
        os.replace(tmp, path)

    store = args.manifest or os.path.join(os.path.abspath(args.hf_home), "models_manifest.json")
    merged = {}
    old = load_plan(store)
    for e in (old or {}).get("files", []):
        merged[(e["repo"], e["revision"], e["file"])] = e
    for e in entries:
        merged[(e["repo"], e["revision"], e["file"])] = e
    dump(store, header | {"note": "merged over all runs that used this store",
                          "files": sorted(merged.values(), key=lambda e: (e["repo"], e["file"])),
                          "extras": extras or (old or {}).get("extras", [])})
    copy = args.manifest_copy or os.path.join(os.environ.get("VGEN_ROOT", PROJECT), "env", "models_manifest.json")
    dump(copy, header | {"files": entries, "extras": extras})
    log(f"manifests: {store} and {copy}")


# ------------------------------------------------------------------------------------------------
def select(machine: str, keys: str | None) -> list[dict]:
    items = [it for it in ITEMS if machine == "all" or machine in it["machines"]]
    if keys:
        want = [k.strip() for k in keys.split(",") if k.strip()]
        unknown = [k for k in want if k not in {it["key"] for it in ITEMS}]
        if unknown:
            raise SystemExit(f"unknown item(s) {unknown}; known: {[it['key'] for it in ITEMS]}")
        items = [it for it in ITEMS if it["key"] in want]
    return items


def run_dry(args) -> int:
    log(f"dry run: metadata only from {args.meta_endpoint}; no model file is downloaded")
    p = build_plan(args.meta_endpoint, ITEMS)
    tot = totals(p["items"])
    extras = {}
    for name, spec in EXTRAS.items():
        extras[name] = spec | {"size": http_head_size(spec["url"]), "opt_in": f"--extras {name}"}
    print()
    print(f"{'item':15s} {'repo@revision':60s} {'files':>5s} {'size':>10s}  machines")
    for it in p["items"]:
        print(f"{it['key']:15s} {it['repo'] + '@' + it['revision'][:12]:60s} {len(it['files']):5d} "
              f"{it['bytes'] / 1e9:8.2f} GB  {','.join(it['machines'])}")
        if args.list_files:
            for f in it["files"]:
                print(f"{'':17s}{f['file']:58s} {f['size']:>14,d}  {'sha256 ' + f['sha256'][:16] if f['lfs'] else 'blob ' + str(f['blob_id'])[:16]}")
    print()
    for m in ("A", "B"):
        print(f"machine {m}: {tot[m]['files']} files, {gb(tot[m]['bytes'])}")
    print(f"union (one copy in a shared /root/autodl-fs): {gb(tot['union']['bytes'])}")
    for name, e in extras.items():
        size = f"{e['size'] / 2 ** 20:.0f} MiB" if e["size"] else "size unknown"
        print(f"optional extra '{name}' ({e['opt_in']}): {size} from {e['url']} - not in the totals")
    for k, n in p["notes"].items():
        print(f"note: exp/gate_run.py Hub.encode() online would also fetch {n['extra_files_beyond_subset']} files, "
              f"{gb(n['extra_bytes_beyond_subset'])}, for {k}; runs must use HF_HUB_OFFLINE=1")
    plan = {"schema": 1, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "created_by": "deploy/download_models.py --dry-run (metadata only, no weights downloaded)",
            "meta_endpoint": args.meta_endpoint, "hf_home_default": DEFAULT_HF_HOME,
            "items": p["items"], "totals": tot, "extras": extras,
            "notes": {"gate_run_hub_encode_online_extra": p["notes"]}}
    if args.plan_out:
        with open(args.plan_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(plan, f, indent=1)
        log(f"plan written: {args.plan_out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--machine", choices=["A", "B", "all"], help="profile; required unless --dry-run")
    ap.add_argument("--items", help="comma-separated item keys instead of the machine profile")
    ap.add_argument("--extras", default="", help="comma-separated opt-in extras: " + ",".join(EXTRAS))
    ap.add_argument("--hf-home", default=os.environ.get("HF_HOME") or DEFAULT_HF_HOME)
    ap.add_argument("--torch-home", default=os.environ.get("TORCH_HOME") or DEFAULT_TORCH_HOME)
    ap.add_argument("--dry-run", action="store_true", help="metadata only: print the file list and sizes")
    ap.add_argument("--list-files", action="store_true", help="with --dry-run: print every file")
    ap.add_argument("--plan-out", help="with --dry-run: write the plan JSON here")
    ap.add_argument("--plan", default=DEFAULT_PLAN, help="plan with the expected hashes (default: %(default)s)")
    ap.add_argument("--meta-source", choices=["auto", "live", "plan"], default="auto")
    ap.add_argument("--meta-endpoint", default=META_ENDPOINT, help="where expected hashes come from")
    ap.add_argument("--verify-only", action="store_true", help="no downloads; check presence, size, hashes")
    ap.add_argument("--quick", action="store_true", help="with --verify-only: presence and size only")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--progress-secs", type=float, default=30)
    ap.add_argument("--manifest", help="store manifest (default: $HF_HOME/models_manifest.json)")
    ap.add_argument("--manifest-copy", help="this run's manifest (default: <project>/env/models_manifest.json)")
    ap.add_argument("--xet", action="store_true", help="allow the hf_xet backend (default: plain HTTPS)")
    args = ap.parse_args(argv)
    args.extras = [x.strip() for x in args.extras.split(",") if x.strip()]
    bad = [x for x in args.extras if x not in EXTRAS]
    if bad:
        ap.error(f"unknown extras {bad}")
    if args.dry_run:
        return run_dry(args)
    if not args.machine and not args.items:
        ap.error("--machine (or --items) is required")
    items = select(args.machine or "all", args.items)
    return run_real(args, items)


if __name__ == "__main__":
    sys.exit(main())

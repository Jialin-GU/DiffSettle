#!/usr/bin/env bash
# Create (or re-check) the pinned Python environment for the VGEN cloud runs (AutoDL, Linux x86_64).
#
#   bash deploy/setup_env.sh [--with-lpips] [--venv DIR] [--python PATH] [--keep-proxy] [--dry-run]
#
# * torch==2.6.0 from the default PyPI mirror; its Linux wheel is built for CUDA 12.4, and the script
#   stops if torch.version.cuda is not "12.4".
# * then the pins in deploy/requirements-cloud.txt (+ requirements-lpips.txt with --with-lpips).
# * writes env/pip_freeze.txt, env/nvidia_smi.txt and env/versions.json under the project root.
# Idempotent: packages already at their pins are not reinstalled; the env/ records are rewritten.
# Works in AutoDL no-GPU mode. In GPU mode, run it again (fast) or run verify_env.py to record the GPU.
set -euo pipefail

DEPLOY_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${VGEN_ROOT:-$(cd "$DEPLOY_DIR/.." && pwd)}
ENV_DIR="$ROOT/env"
TORCH_PIN=2.6.0
CUDA_WANT=12.4
TORCHVISION_PIN=0.21.0
PY_PREFERRED=3.12
MIN_FREE_GB=10            # torch + its CUDA wheels need about 5 GB; keep headroom

VENV=${VGEN_VENV:-}
WITH_LPIPS=0
DRY_RUN=0
KEEP_PROXY=0
BASE_PY=""

usage() {
  sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
  case "$1" in
    --with-lpips) WITH_LPIPS=1 ;;
    --venv) VENV=$2; shift ;;
    --python) BASE_PY=$2; shift ;;
    --keep-proxy) KEEP_PROXY=1 ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

say() { printf '[setup %s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
die() { printf '[setup %s] ERROR: %s\n' "$(date '+%H:%M:%S')" "$*" >&2; exit 1; }
run() {
  printf '+ %s\n' "$*"
  if [ "$DRY_RUN" = 1 ]; then return 0; fi
  "$@"
}

py_version() { "$1" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null; }
py_ok() {
  local v
  v=$(py_version "$1") || return 1
  case "$v" in 3.11.*|3.12.*|3.13.*) return 0 ;; *) return 1 ;; esac
}
# Free space in GB at a path, or at its nearest existing parent.
free_gb() {
  local p=$1
  while [ ! -d "$p" ] && [ "$p" != "/" ]; do p=$(dirname "$p"); done
  df -Pk "$p" 2>/dev/null | awk 'NR == 2 { printf "%d", $4 / 1048576 }'
}

[ "$DRY_RUN" = 1 ] && say "dry run: nothing will be installed or written"
say "project root: $ROOT"

# 0. The academic acceleration proxy is for GitHub / Hugging Face; pip uses the image's mirror directly.
if [ "$KEEP_PROXY" = 0 ] && [ -n "${http_proxy:-}${https_proxy:-}${HTTP_PROXY:-}${HTTPS_PROXY:-}" ]; then
  say "proxy variables are set (academic acceleration?); unsetting them for this script (--keep-proxy keeps them)"
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
fi

# 1. Where the environment lives: an existing one first (same order as deploy/env.sh), else the
#    system disk, else the data disk when the system disk is short of space.
if [ -z "$VENV" ]; then
  for c in /root/venvs/vgen /root/autodl-tmp/venvs/vgen; do
    if [ -x "$c/bin/python" ]; then VENV=$c; break; fi
  done
fi
if [ -z "$VENV" ]; then
  VENV=/root/venvs/vgen
  fs=$(free_gb /root)
  if [ "${fs:-0}" -lt "$MIN_FREE_GB" ] && [ -d /root/autodl-tmp ]; then
    say "system disk has only ${fs:-?} GB free; putting the environment on the data disk"
    VENV=/root/autodl-tmp/venvs/vgen
  fi
fi
VPY="$VENV/bin/python"

# 2. Create it if needed (venv from a Python 3.11-3.13, 3.12 preferred; conda as the fallback).
if [ -x "$VPY" ]; then
  py_ok "$VPY" || die "$VENV exists but has Python $(py_version "$VPY"); need 3.11-3.13. Remove it or pass --venv"
  say "environment exists: $VENV (Python $(py_version "$VPY"))"
else
  if [ -z "$BASE_PY" ]; then
    for c in python3.12 /root/miniconda3/bin/python3.12 /root/miniconda3/bin/python python3 python3.11 python3.13; do
      p=$(command -v "$c" 2>/dev/null || true)
      [ -n "$p" ] || continue
      py_ok "$p" || continue
      case "$(py_version "$p")" in
        3.12.*) BASE_PY=$p; break ;;
        *) [ -n "$BASE_PY" ] || BASE_PY=$p ;;
      esac
    done
  fi
  fs=$(free_gb "$VENV")
  [ "${fs:-0}" -ge "$MIN_FREE_GB" ] || die "only ${fs:-?} GB free for $VENV; need $MIN_FREE_GB GB"
  if [ -n "$BASE_PY" ]; then
    py_ok "$BASE_PY" || die "$BASE_PY is Python $(py_version "$BASE_PY" || echo '?'); need 3.11-3.13"
    v=$(py_version "$BASE_PY")
    case "$v" in
      3.12.*) say "base interpreter: $BASE_PY (Python $v)" ;;
      *) say "WARNING: base interpreter is Python $v; the local pilot used 3.12 (numerics should not depend on it)" ;;
    esac
    run mkdir -p "$(dirname "$VENV")"
    run "$BASE_PY" -m venv "$VENV"
  elif command -v conda >/dev/null 2>&1; then
    say "no Python 3.11-3.13 found; creating a conda environment with Python $PY_PREFERRED"
    run conda create -y -p "$VENV" "python=$PY_PREFERRED" pip
  else
    die "no Python 3.11-3.13 and no conda. Pick an AutoDL image with Python 3.12 (PyTorch or Miniconda), or pass --python"
  fi
fi
PIP=("$VPY" -m pip)

# 3. torch first, alone, so its CUDA build can be checked before anything else is installed.
torch_state() {
  [ -x "$VPY" ] || { echo "missing"; return 0; }
  "$VPY" -c 'import torch; print(torch.__version__, torch.version.cuda)' 2>/dev/null || echo "missing"
}
TV=()
[ "$WITH_LPIPS" = 1 ] && TV=("torchvision==$TORCHVISION_PIN")
st=$(torch_state)
case "$st" in
  "$TORCH_PIN"*" $CUDA_WANT") say "torch already at the pin: $st" ;;
  *)
    say "installing torch==$TORCH_PIN from the default index (current: $st); about 2.5 GB with its CUDA wheels"
    run "${PIP[@]}" install --no-cache-dir "torch==$TORCH_PIN" ${TV[@]+"${TV[@]}"}
    ;;
esac
if [ "$DRY_RUN" = 0 ]; then
  st=$(torch_state)
  case "$st" in
    "$TORCH_PIN"*" $CUDA_WANT") say "torch OK: $st" ;;
    *)
      die "torch check failed: got '$st', need torch $TORCH_PIN with torch.version.cuda == '$CUDA_WANT'.
  The mirror may have served a CPU-only or other build. Do not run experiments with this environment.
  Possible fix (changes the download source, so ask the user first):
    $VPY -m pip install --no-cache-dir --force-reinstall torch==$TORCH_PIN --index-url https://download.pytorch.org/whl/cu124" ;;
  esac
fi

# 4. The other pins. The constraint file stops pip from replacing torch.
CONS=$(mktemp)
trap 'rm -f "$CONS"' EXIT
printf 'torch==%s\n' "$TORCH_PIN" > "$CONS"
[ "$WITH_LPIPS" = 1 ] && printf 'torchvision==%s\n' "$TORCHVISION_PIN" >> "$CONS"
REQS=(-r "$DEPLOY_DIR/requirements-cloud.txt")
[ "$WITH_LPIPS" = 1 ] && REQS+=(-r "$DEPLOY_DIR/requirements-lpips.txt")
run "${PIP[@]}" install --no-cache-dir -c "$CONS" "${REQS[@]}"
printf '+ %s\n' "${PIP[*]} check"
if [ "$DRY_RUN" = 0 ] && ! "${PIP[@]}" check; then
  die "pip check reports broken requirements (see above)"
fi

# 5. Every pin must be exactly what is installed.
PINFILES=("$DEPLOY_DIR/requirements-cloud.txt")
[ "$WITH_LPIPS" = 1 ] && PINFILES+=("$DEPLOY_DIR/requirements-lpips.txt")
if [ "$DRY_RUN" = 0 ]; then
  "$VPY" - "${PINFILES[@]}" <<'PY' || die "installed versions differ from the pins (see above)"
import importlib.metadata as md
import sys

bad = []
for path in sys.argv[1:]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if "==" not in line:
                continue
            name, want = (x.strip() for x in line.split("==", 1))
            try:
                got = md.version(name)
            except md.PackageNotFoundError:
                got = None
            print(f"  {name:18s} pinned {want:10s} installed {got}")
            if got != want:
                bad.append(name)
if bad:
    print("pin mismatch: " + ", ".join(bad))
    sys.exit(1)
PY
fi

# 6. Records for the paper's reproducibility appendix.
if [ "$DRY_RUN" = 1 ]; then
  say "(dry run) would write $ENV_DIR/pip_freeze.txt, nvidia_smi.txt, versions.json"
  exit 0
fi
mkdir -p "$ENV_DIR"
"${PIP[@]}" freeze --all > "$ENV_DIR/pip_freeze.txt"
{
  echo "# nvidia-smi on $(hostname) at $(date '+%F %T %z')"
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    nvidia-smi
    echo
    nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total,compute_cap --format=csv 2>/dev/null \
      || nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
  else
    echo "nvidia-smi not available (AutoDL no-GPU mode?). Run this script or deploy/verify_env.py again in GPU mode."
  fi
} > "$ENV_DIR/nvidia_smi.txt" 2>&1
"$VPY" - "$ENV_DIR/versions.json" "$VENV" "$WITH_LPIPS" <<'PY'
import importlib.metadata as md
import json
import platform
import re
import socket
import subprocess
import sys
import time

out, venv, with_lpips = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
names = ["torch", "diffusers", "transformers", "accelerate", "peft", "huggingface_hub", "safetensors",
         "tokenizers", "numpy", "pillow", "hf-xet", "torchvision", "lpips", "scipy"]
pk = {}
for n in names:
    try:
        pk[n] = md.version(n)
    except md.PackageNotFoundError:
        pk[n] = None
info = {"written": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "written_by": "deploy/setup_env.sh",
        "host": socket.gethostname(), "python": platform.python_version(), "python_executable": sys.executable,
        "venv": venv, "with_lpips": with_lpips, "platform": platform.platform(), "packages": pk}
try:
    with open("/etc/os-release", encoding="utf-8") as f:
        rel = dict(line.rstrip("\n").split("=", 1) for line in f if "=" in line)
    info["os"] = rel.get("PRETTY_NAME", "").strip('"')
except OSError:
    pass
try:
    import torch

    t = {"version": torch.__version__, "cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
    try:
        t["cudnn"] = torch.backends.cudnn.version()
    except Exception as e:  # noqa: BLE001 - record, do not fail
        t["cudnn"] = repr(e)
    if t["cuda_available"]:
        t["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    info["torch"] = t
except Exception as e:  # noqa: BLE001
    info["torch"] = {"error": repr(e)}
try:
    cfg = subprocess.run([sys.executable, "-m", "pip", "config", "list"], capture_output=True, text=True,
                         timeout=60).stdout
    info["pip_config"] = [re.sub(r"://[^/@\s]+@", "://<redacted>@", x) for x in cfg.strip().splitlines()]
except Exception as e:  # noqa: BLE001
    info["pip_config"] = repr(e)
info["mode"] = "gpu" if info.get("torch", {}).get("cuda_available") else "no-gpu"
with open(out, "w", encoding="utf-8") as f:
    json.dump(info, f, indent=1)
print(f"  wrote {out}: torch {info.get('torch', {}).get('version')} cuda {info.get('torch', {}).get('cuda')}, mode {info['mode']}")
PY
say "records: $ENV_DIR/pip_freeze.txt, $ENV_DIR/nvidia_smi.txt, $ENV_DIR/versions.json"
say "environment ready: $VENV  (load it with: . deploy/env.sh)"

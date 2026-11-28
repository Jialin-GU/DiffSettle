#!/usr/bin/env bash
# Download + verify the pinned models on an AutoDL machine (wrapper around download_models.py).
#
#   bash deploy/download_models.sh --machine A|B [--verify-only] [--extras lpips] [--no-turbo]
#                                  [--hf-endpoint URL] [--dry-run] [other download_models.py options]
#
# Switches AutoDL's academic acceleration on for the download (source /etc/network_turbo, covers
# huggingface.co and GitHub) and off again afterwards (unset http_proxy https_proxy).
# --hf-endpoint https://hf-mirror.com uses a mirror instead. ONLY with the user's approval. The expected
# hashes then come from deploy/models_plan.json (made against huggingface.co), never from the mirror.
set -euo pipefail

DEPLOY_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TURBO=auto
ENDPOINT=""
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --turbo) TURBO=1 ;;
    --no-turbo) TURBO=0 ;;
    --hf-endpoint) ENDPOINT=$2; shift ;;
    -h|--help) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) ARGS+=("$1") ;;
  esac
  shift
done

# shellcheck disable=SC1091
. "$DEPLOY_DIR/env.sh"
export HF_HUB_OFFLINE=0

if [ -n "$ENDPOINT" ]; then
  export HF_ENDPOINT="$ENDPOINT"
  echo "NOTE: downloading from $HF_ENDPOINT (user-approved mirror); hashes are checked against deploy/models_plan.json"
  [ "$TURBO" = auto ] && TURBO=0
  ARGS=(--meta-source plan ${ARGS[@]+"${ARGS[@]}"})
fi
[ "$TURBO" = auto ] && TURBO=1

turbo_on() {
  if [ -r /etc/network_turbo ]; then
    set +u
    # shellcheck disable=SC1091
    . /etc/network_turbo
    set -u
    echo "academic acceleration: on (http_proxy=${http_proxy:-<unset>})"
  else
    echo "NOTE: /etc/network_turbo not found (not an AutoDL instance?); continuing without acceleration"
  fi
}
turbo_off() {
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY
  echo "academic acceleration: off"
}

[ "$TURBO" = 1 ] && turbo_on
echo "+ $VGEN_PY $DEPLOY_DIR/download_models.py ${ARGS[*]-}"
set +e
"$VGEN_PY" "$DEPLOY_DIR/download_models.py" ${ARGS[@]+"${ARGS[@]}"}
rc=$?
set -e
[ "$TURBO" = 1 ] && turbo_off

# exp/steer_run.py expects CLIP as a plain folder (VGEN_CLIP_PATH, default $SHARE/models/clip-vit-large-patch14):
# point that path at the verified snapshot instead of keeping a second copy.
SNAP="$HF_HOME/hub/models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41"
LINK="$VGEN_PROJECT_SHARE/models/clip-vit-large-patch14"
if [ "$rc" = 0 ] && [ -f "$SNAP/model.safetensors" ] && [ ! -e "$LINK" ]; then
  mkdir -p "$(dirname "$LINK")"
  if ln -s "$SNAP" "$LINK" 2>/dev/null; then
    echo "CLIP folder for E4: $LINK -> $SNAP"
  else
    echo "NOTE: cannot create the link $LINK (file storage without symlinks?); set VGEN_CLIP_PATH=$SNAP in the queue env"
  fi
fi
exit "$rc"

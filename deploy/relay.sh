#!/usr/bin/env bash
# Copy files from one cloud machine to the other through this PC (tar stream over two SSH connections),
# with a SHA-256 manifest checked on the receiving side. Needed only if /root/autodl-fs is NOT shared
# by A and B (see `deploy/pipeline.sh fs-check`); with a shared file storage the queues hand data over there.
#
#   bash deploy/relay.sh [--dry-run] [--force] <src_host> <dst_host> <path> [<path> ...]
#
# Paths: relative = under $REMOTE_ROOT, absolute = as is (same path on both machines). Existing identical
# files are skipped; a different existing file stops the copy unless --force (old copy kept as *.relay-old).
set -euo pipefail
# shellcheck disable=SC1091
. "$(dirname "${BASH_SOURCE[0]}")/lib_local.sh"

FORCE=0
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --force) FORCE=1 ;;
    -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) vg_die "unknown option: $1" ;;
    *) ARGS+=("$1") ;;
  esac
  shift
done
[ ${#ARGS[@]} -ge 3 ] || vg_die "usage: deploy/relay.sh <src_host> <dst_host> <path> [<path> ...]"
SRC=${ARGS[0]} DST=${ARGS[1]}
PATHS=("${ARGS[@]:2}")
for p in "${PATHS[@]}"; do
  case "$p" in /*) case "$p" in *..*|*' '*) vg_die "bad path '$p'" ;; esac ;; *) vg_check_relpath "$p" ;; esac
done
STAMP=$(date +%Y%m%d-%H%M%S)

PREP="$(vg_assign ROOT "$REMOTE_ROOT" PATHS "${PATHS[*]}" STAMP "$STAMP")
$(cat <<'EOF'
set -eu
cd /
names=()
for p in $PATHS; do
  case "$p" in /*) a="$p" ;; *) a="$ROOT/$p" ;; esac
  [ -e "$a" ] || { echo "ERROR: $a not found on $(hostname)" >&2; exit 4; }
  names+=("${a#/}")
done
W="$ROOT/.outgoing/relay-$STAMP"; mkdir -p "$W"
find "${names[@]}" -type f ! -name '*.tmp' ! -name '*.tmp*' ! -name '*.part' -print0 | LC_ALL=C sort -z > "$W/files0"
xargs -0 -r sha256sum < "$W/files0" > "$W/MANIFEST.sha256"
echo "FILES=$(wc -l < "$W/MANIFEST.sha256")"
echo "BYTES=$(xargs -0 -r stat -c %s < "$W/files0" | awk '{ s += $1 } END { printf "%d", s }')"
echo "DIGEST=$(sha256sum "$W/MANIFEST.sha256" | cut -c1-64)"
EOF
)"
SEND="$(vg_assign ROOT "$REMOTE_ROOT" STAMP "$STAMP")
$(cat <<'EOF'
cd / && W="${ROOT#/}/.outgoing/relay-$STAMP"
tar -cf - --null -T "/$W/files0" "$W/MANIFEST.sha256"
EOF
)"
RECV="$(vg_assign ROOT "$REMOTE_ROOT" STAMP "$STAMP" FORCE "$FORCE")
$(cat <<'EOF'
set -eu
IN="$ROOT/.incoming/relay-$STAMP"; mkdir -p "$IN"
tar -xf - -C "$IN"
M="$IN/${ROOT#/}/.outgoing/relay-$STAMP/MANIFEST.sha256"
( cd "$IN" && sha256sum -c --quiet "$M" ) || { echo "ERROR: received files fail the manifest; kept in $IN" >&2; exit 6; }
new=0 same=0 conflict=0
while read -r h f; do
  f=${f#\*}   # sha256sum binary-mode marker (non-Linux builds)
  if [ -e "/$f" ]; then
    if [ "$(sha256sum "/$f" | cut -c1-64)" = "$h" ]; then same=$((same + 1)); continue; fi
    if [ "$FORCE" != 1 ]; then conflict=$((conflict + 1)); echo "CONFLICT: /$f differs (not replaced)"; continue; fi
    mv -f "/$f" "/$f.relay-old"
  fi
  mkdir -p "$(dirname "/$f")"; mv -f "$IN/$f" "/$f"; new=$((new + 1))
done < "$M"
echo "DIGEST=$(sha256sum "$M" | cut -c1-64)"
echo "placed $new new, $same already identical, $conflict conflicts on $(hostname)"
rm -rf "$IN"
[ "$conflict" = 0 ]
EOF
)"
CLEAN="$(vg_assign ROOT "$REMOTE_ROOT" STAMP "$STAMP")
rm -rf \"\$ROOT/.outgoing/relay-\$STAMP\""

vg_log "relay $SRC -> $DST: ${PATHS[*]}"
if [ "$DRY_RUN" = 1 ]; then
  vg_ssh_bash "$SRC" "list + manifest" "$PREP"
  echo "+ (stream)  ssh $SRC <send script>  |  ssh $DST <receive script>" >&2
  vg_ssh_bash "$SRC" "send (tar to stdout)" "$SEND"
  vg_ssh_bash "$DST" "receive (tar from stdin), check, place" "$RECV"
  vg_ssh_bash "$SRC" "clean up" "$CLEAN"
  exit 0
fi
OUT=$(vg_ssh_bash "$SRC" "list + manifest" "$PREP") || vg_die "listing on $SRC failed"
D1=$(printf '%s\n' "$OUT" | sed -n 's/^DIGEST=//p')
vg_log "$(printf '%s\n' "$OUT" | sed -n 's/^FILES=//p') files, $(printf '%s\n' "$OUT" | sed -n 's/^BYTES=//p') bytes; manifest ${D1:0:16}"
set +e
OUT2=$(vg_ssh_bash "$SRC" "send" "$SEND" | vg_ssh_bash "$DST" "receive" "$RECV")
RC=$?
set -e
printf '%s\n' "$OUT2" | grep -v '^DIGEST=' >&2 || true
D2=$(printf '%s\n' "$OUT2" | sed -n 's/^DIGEST=//p')
VG_TRACE=0 vg_ssh_bash "$SRC" "clean up" "$CLEAN" || true
[ "$RC" = 0 ] || vg_die "relay failed (exit $RC)"
[ "$D1" = "$D2" ] || vg_die "manifest digests differ: $SRC $D1 vs $DST $D2"
vg_log "relay OK, manifest sha256 $D1 on both sides"

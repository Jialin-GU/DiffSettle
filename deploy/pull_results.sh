#!/usr/bin/env bash
# Bring results back from a cloud machine: on the remote, list the files, write a SHA-256 manifest and tar
# them; scp the archive and the manifest back; check the archive SHA-256; extract into
#   results/cloud/<machine>/<timestamp>/
# and check every file against the manifest. Run from Windows Git Bash.
#
#   bash deploy/pull_results.sh [--dry-run] [--force] [--light] [--gzip] [--keep-archive]
#                               [--path P]... [--label NAME] <host>
#
#   --path P    what to pull; relative = under $REMOTE_ROOT (default /root/vgen), absolute = as is.
#               Default: env logs state $REMOTE_PROJECT_SHARE/results  (the queues write results there).
#               Inside the pulled folder: relative paths stay as they are, paths under /root/autodl-fs
#               become share/..., other absolute paths abs/...
#   --light     skip large arrays (*.npy *.npz *.pt *.pth *.safetensors *.tar*): JSON, PNG, logs, manifests
#   --gzip      compress on the remote (worth it for --light; trajectories barely compress)
#   --force     pull even if nothing changed since the last pull of the same selection
#   --check-only  only report whether anything changed since the last verified pull (exit 0 = no change,
#               10 = changed or never pulled); used by `deploy/pipeline.sh shutdown-check`
#   --dry-run   print every command; contact no host
set -euo pipefail
# shellcheck disable=SC1091
. "$(dirname "${BASH_SOURCE[0]}")/lib_local.sh"

FORCE=0 LIGHT=0 GZIP=0 KEEP=0 CHECK_ONLY=0 LABEL="" HOST=""
PATHS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --force) FORCE=1 ;;
    --light) LIGHT=1 ;;
    --gzip) GZIP=1 ;;
    --keep-archive) KEEP=1 ;;
    --check-only) CHECK_ONLY=1 ;;
    --path) PATHS+=("$2"); shift ;;
    --label) LABEL=$2; shift ;;
    -h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) vg_die "unknown option: $1" ;;
    *) [ -z "$HOST" ] || vg_die "one host per call"; HOST=$1 ;;
  esac
  shift
done
[ -n "$HOST" ] || vg_die "no host given (e.g. deploy/pull_results.sh vgen-a)"
[ ${#PATHS[@]} -gt 0 ] || PATHS=(env logs state "$REMOTE_PROJECT_SHARE/results")
for p in "${PATHS[@]}"; do
  case "$p" in
    /*) case "$p" in *..*|*' '*|*,*) vg_die "bad path '$p'" ;; esac ;;
    *) vg_check_relpath "$p"; case "$p" in *,*) vg_die "bad path '$p'" ;; esac ;;
  esac
done
[ -n "$LABEL" ] || LABEL=$(vg_machine_of "$HOST")
[ "$LABEL" != X ] || LABEL=$(printf '%s' "$HOST" | tr -c 'A-Za-z0-9_.-' '_')
DEST_BASE="$PULL_DEST/$LABEL"
STAMP=$(date +%Y%m%d-%H%M%S)
SEL="light=$LIGHT paths=${PATHS[*]}"
SELKEY=$(printf '%s' "$SEL" | sha256sum | cut -c1-16)
INDEX="$DEST_BASE/.pulls.tsv"
vg_log "pull from $HOST ($LABEL): $SEL"

# Remote step 1: list the selection, cheap fingerprint (path, size, mtime) for "anything new?".
# The archive is built on the data disk (or in the project dir if there is none), not on the system disk.
: "${REMOTE_TMP:=/root/autodl-tmp/.vgen_outgoing}"
PREP="$(vg_assign ROOT "$REMOTE_ROOT" PATHS "${PATHS[*]}" LIGHT "$LIGHT" STAMP "$STAMP" TMPBASE "$REMOTE_TMP")
$(cat <<'EOF'
set -eu
cd /
names=()
for p in $PATHS; do
  case "$p" in /*) a="$p" ;; *) a="$ROOT/$p" ;; esac
  if [ -e "$a" ]; then names+=("${a#/}"); else echo "NOTE=not on this machine: $a"; fi
done
[ ${#names[@]} -gt 0 ] || { echo "ERR=nothing to pull"; exit 4; }
if [ -d "$(dirname "$TMPBASE")" ]; then W="$TMPBASE/pull-$STAMP"; else W="$ROOT/.outgoing/pull-$STAMP"; fi
mkdir -p "$W"
ex=(! -name '*.tmp' ! -name '*.tmp*' ! -name '*.part' ! -name '*.incomplete')
if [ "$LIGHT" = 1 ]; then
  ex+=(! -name '*.npy' ! -name '*.npz' ! -name '*.pt' ! -name '*.pth' ! -name '*.safetensors' ! -name '*.tar' ! -name '*.tar.gz')
fi
find "${names[@]}" -type f "${ex[@]}" ! -path "${ROOT#/}/.outgoing/*" ! -path "${TMPBASE#/}/*" ! -path "${ROOT#/}/state/pull.done" -print0 | LC_ALL=C sort -z > "$W/files0"
echo "FILES=$(tr -cd '\0' < "$W/files0" | wc -c)"
echo "BYTES=$(xargs -0 -r stat -c %s < "$W/files0" | awk '{ s += $1 } END { printf "%d", s }')"
echo "FP=$(xargs -0 -r stat -c '%n %s %Y' < "$W/files0" | sha256sum | cut -c1-64)"
echo "FREE=$(df -PB1 "$W" | awk 'NR == 2 { print $4 }')"
echo "WORK=$W"
EOF
)"

# Remote step 2: manifest + archive (member names mapped as described above).
pack_script() {  # work dir
  vg_assign ROOT "$REMOTE_ROOT" SHARE "$REMOTE_SHARE" W "$1" GZIP "$GZIP"
  cat <<'EOF'
set -eu
cd /
R="${ROOT#/}"; S="${SHARE#/}"
name() { case "$1" in "$R"/*) printf '%s' "${1#"$R"/}" ;; "$S"/*) printf 'share/%s' "${1#"$S"/}" ;; *) printf 'abs/%s' "$1" ;; esac; }
: > "$W/PULL_MANIFEST.sha256"
while IFS= read -r -d '' f; do
  printf '%s  %s\n' "$(sha256sum "$f" | cut -c1-64)" "$(name "$f")" >> "$W/PULL_MANIFEST.sha256"
done < "$W/files0"
X="s,^$R/,@R@/,;s,^$S/,@S@/,;s,^\([^@]\),abs/\1,;s,^@R@/,,;s,^@S@/,share/,"
if [ "$GZIP" = 1 ]; then A="$W/data.tar.gz"; Z=-z; else A="$W/data.tar"; Z=; fi
rc=0
tar -c $Z -f "$A" --no-recursion --transform="$X" --null -T "$W/files0" || rc=$?
[ "$rc" -le 1 ] || { echo "ERR=tar failed ($rc)"; exit 5; }
[ "$rc" = 0 ] || echo "NOTE=some files changed while being archived (a job is still writing); they will fail the check"
echo "ARCHIVE=$A"
echo "ARCHIVE_SHA256=$(sha256sum "$A" | cut -c1-64)"
echo "MANIFEST_SHA256=$(sha256sum "$W/PULL_MANIFEST.sha256" | cut -c1-64)"
EOF
}

clean_script() {  # work dir
  vg_assign ROOT "$REMOTE_ROOT" W "$1" SEL "$SEL"
  cat <<'EOF'
rm -rf "$W"
mkdir -p "$ROOT/state"
printf 'end=%s\nselection=%s\n' "$(date '+%F %T %z')" "$SEL" > "$ROOT/state/pull.done"
EOF
}

if [ "$DRY_RUN" = 1 ]; then
  vg_ssh_bash "$HOST" "list files + fingerprint" "$PREP"
  DW="$REMOTE_TMP/pull-$STAMP"
  vg_ssh_bash "$HOST" "manifest + tar" "$(pack_script "$DW")"
  vg_run scp "${VG_SSH_OPTS[@]}" "$HOST:$DW/data.tar$([ "$GZIP" = 1 ] && echo .gz)" \
    "$HOST:$DW/PULL_MANIFEST.sha256" "$DEST_BASE/$STAMP.partial/"
  echo "+ check the archive SHA-256, tar -xf into $DEST_BASE/$STAMP.partial, sha256sum -c PULL_MANIFEST.sha256,"
  echo "  rename to $DEST_BASE/$STAMP, write PULL_INFO.json, append to $INDEX"
  vg_ssh_bash "$HOST" "clean up + marker" "$(clean_script "$DW")"
  exit 0
fi

kv() { printf '%s\n' "$1" | sed -n "s/^$2=//p" | tail -n 1; }
OUT=$(vg_ssh_bash "$HOST" "list files + fingerprint" "$PREP") || vg_die "listing on $HOST failed: $OUT"
printf '%s\n' "$OUT" | sed -n 's/^NOTE=/  note: /p' >&2
FILES=$(kv "$OUT" FILES); BYTES=$(kv "$OUT" BYTES); FP=$(kv "$OUT" FP); FREE=$(kv "$OUT" FREE); WORK=$(kv "$OUT" WORK)
vg_log "$FILES files, $BYTES bytes on $HOST"
LAST=$( [ -f "$INDEX" ] && awk -F'\t' -v k="$SELKEY" '$2 == k && $4 == "true" { fp = $3; st = $1 } END { if (fp) print st " " fp }' "$INDEX" || true)
if [ "$CHECK_ONLY" = 1 ]; then
  VG_TRACE=0 vg_ssh_bash "$HOST" "clean up" "rm -rf $(printf '%q' "$WORK")"
  if [ -n "$LAST" ] && [ "${LAST#* }" = "$FP" ]; then echo "UNCHANGED since the pull of ${LAST%% *}"; exit 0; fi
  if [ -n "$LAST" ]; then echo "CHANGED since the pull of ${LAST%% *}"; else echo "NEVER PULLED (this selection)"; fi
  exit 10
fi
if [ -n "$LAST" ] && [ "${LAST#* }" = "$FP" ] && [ "$FORCE" != 1 ]; then
  vg_log "nothing changed since the pull of ${LAST%% *} (same selection); --force pulls again"
  VG_TRACE=0 vg_ssh_bash "$HOST" "clean up" "rm -rf $(printf '%q' "$WORK")"
  exit 0
fi
if [ "$GZIP" = 0 ] && [ "${FREE:-0}" -lt $((BYTES + BYTES / 20)) ]; then
  VG_TRACE=0 vg_ssh_bash "$HOST" "clean up" "rm -rf $(printf '%q' "$WORK")"
  vg_die "not enough free space on $HOST for the archive ($FREE free, $BYTES needed): use --light or --path subsets"
fi
OUT2=$(vg_ssh_bash "$HOST" "manifest + tar" "$(pack_script "$WORK")") || vg_die "packing on $HOST failed: $OUT2"
printf '%s\n' "$OUT2" | sed -n 's/^NOTE=/  note: /p' >&2
RARCH=$(kv "$OUT2" ARCHIVE); RSHA=$(kv "$OUT2" ARCHIVE_SHA256); MSHA=$(kv "$OUT2" MANIFEST_SHA256)
echo "remote archive sha256: $RSHA"

PART="$DEST_BASE/$STAMP.partial"
mkdir -p "$PART"
vg_run scp "${VG_SSH_OPTS[@]}" "$HOST:$RARCH" "$HOST:$WORK/PULL_MANIFEST.sha256" "$PART/" || vg_die "scp failed (remote files kept in $WORK)"
LARCH="$PART/$(basename "$RARCH")"
LSHA=$(sha256sum "$LARCH" | cut -c1-64)
echo "local  archive sha256: $LSHA"
[ "$LSHA" = "$RSHA" ] || vg_die "archive SHA-256 mismatch; kept $LARCH and the remote copy for inspection"
[ "$(sha256sum "$PART/PULL_MANIFEST.sha256" | cut -c1-64)" = "$MSHA" ] || vg_die "manifest SHA-256 mismatch"
tar --force-local -xf "$LARCH" -C "$PART"
VERIFIED=true
if ! (cd "$PART" && sha256sum -c --quiet PULL_MANIFEST.sha256); then
  VERIFIED=false
  vg_warn "some files differ from the manifest (changed while archiving?); kept as $DEST_BASE/$STAMP.unverified"
fi
if [ "$KEEP" = 1 ]; then mkdir -p "$DEST_BASE/archives"; mv "$LARCH" "$DEST_BASE/archives/$STAMP-$(basename "$LARCH")"; else rm -f "$LARCH"; fi
cat > "$PART/PULL_INFO.json" <<EOF
{"host_alias": "$HOST", "machine": "$LABEL", "stamp": "$STAMP", "selection": "$SEL", "files": $FILES, "bytes": $BYTES,
 "archive_sha256": "$RSHA", "manifest_sha256": "$MSHA", "fingerprint": "$FP", "verified": $VERIFIED,
 "remote_root": "$REMOTE_ROOT", "pulled_by": "deploy/pull_results.sh"}
EOF
FINAL="$DEST_BASE/$STAMP"
[ "$VERIFIED" = true ] || FINAL="$DEST_BASE/$STAMP.unverified"
mv "$PART" "$FINAL"
printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$STAMP" "$SELKEY" "$FP" "$VERIFIED" "$FILES" "$SEL" >> "$INDEX"
VG_TRACE=0 vg_ssh_bash "$HOST" "clean up + marker" "$(clean_script "$WORK")" || true
vg_log "pulled into $FINAL ($FILES files, verified=$VERIFIED)"
[ "$VERIFIED" = true ]

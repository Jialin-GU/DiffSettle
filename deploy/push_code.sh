#!/usr/bin/env bash
# Pack the project subset needed on the cloud, scp it to the machine(s), unpack it there and print the
# SHA-256 of the archive on both sides. Run from Windows Git Bash (no rsync needed: tar + scp).
#
#   bash deploy/push_code.sh [--dry-run] [--force] <host> [<host> ...]      e.g. vgen-a vgen-b
#
# Packs vgen/ exp/ tools/ deploy/ GATE.md GATE.sha256 docs/PREREG_ADDENDUM.md (+ .sha256), docs/RUNNERS.md and
# docs/GATE_RUNNER_CHANGES.md when present; never .venv, results, contracts/out, contracts/cache, paper,
# __pycache__, deploy/pipeline.env, deploy/.state. The remote copy goes to $REMOTE_ROOT (default /root/vgen);
# the previous code is kept in $REMOTE_ROOT/.incoming/previous/. A per-file SHA-256 list (CODE_MANIFEST.sha256)
# travels inside the archive and is checked after unpacking.
#   --dry-run  build the archive locally, list it and print every remote command; contact no host
#   --force    push even when the same code is already there or jobs are running there
set -euo pipefail
# shellcheck disable=SC1091
. "$(dirname "${BASH_SOURCE[0]}")/lib_local.sh"

FORCE=0
HOSTS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --force) FORCE=1 ;;
    -h|--help) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) vg_die "unknown option: $1" ;;
    *) HOSTS+=("$1") ;;
  esac
  shift
done
[ ${#HOSTS[@]} -gt 0 ] || vg_die "no host given (e.g. deploy/push_code.sh vgen-a vgen-b)"

cd "$VG_PROJECT_ROOT"
REQUIRED=(vgen exp deploy GATE.md docs/PREREG_ADDENDUM.md)
OPTIONAL=(tools GATE.sha256 docs/PREREG_ADDENDUM.sha256 docs/RUNNERS.md docs/GATE_RUNNER_CHANGES.md)
INCLUDE=()
for p in "${REQUIRED[@]}"; do
  [ -e "$p" ] || vg_die "required path missing: $p"
  INCLUDE+=("$p")
done
for p in "${OPTIONAL[@]}"; do
  if [ -e "$p" ]; then INCLUDE+=("$p"); else vg_log "optional path not present, skipped: $p"; fi
done

TMPD=$(mktemp -d "${TMPDIR:-/tmp}/vgen_push.XXXXXX")
trap 'rm -rf "$TMPD"' EXIT
for p in "${INCLUDE[@]}"; do
  if [ -d "$p" ]; then
    find "$p" -type f \
      ! -path '*/__pycache__/*' ! -name '*.pyc' ! -path '*/.pytest_cache/*' ! -path '*/.ipynb_checkpoints/*' \
      ! -path '*/.venv/*' ! -path 'results/*' ! -path 'contracts/out/*' ! -path 'contracts/cache/*' ! -path 'paper/*' \
      ! -path 'deploy/.state/*' ! -path 'deploy/pipeline.env' ! -name '*.log' ! -name '*.tmp'
  else
    printf '%s\n' "$p"
  fi
done | LC_ALL=C sort -u > "$TMPD/files.lst"
NFILES=$(wc -l < "$TMPD/files.lst" | tr -d ' ')

# Shell scripts with Windows line endings break bash on Linux; refuse them at the source.
# (Byte count with tr: MSYS grep strips CR in text mode and is not reliable here.)
CRLF=$(grep -E '\.sh$|\.env$' "$TMPD/files.lst" | while IFS= read -r f; do
  [ "$(tr -cd '\r' < "$f" | wc -c | tr -d ' ')" = 0 ] || printf '%s ' "$f"
done)
[ -z "$CRLF" ] || vg_die "CRLF line endings in: $CRLF  (fix with: sed -i 's/\r\$//' <file>)"
# Never ship private keys or obvious secrets.
SECRET=$(xargs -d '\n' grep -l -E 'BEGIN [A-Z ]*PRIVATE KEY|hf_[A-Za-z0-9]{30,}' < "$TMPD/files.lst" 2>/dev/null || true)
[ -z "$SECRET" ] || vg_die "files that look like they contain a secret: $SECRET"

xargs -d '\n' sha256sum < "$TMPD/files.lst" | sed -E 's/^([0-9a-f]{64}) [ *]/\1  /' > "$TMPD/CODE_MANIFEST.sha256"
CODE_ID=$(sha256sum "$TMPD/CODE_MANIFEST.sha256" | cut -c1-64)
STAMP=$(date +%Y%m%d-%H%M%S)
ARCH="$TMPD/vgen_code-$STAMP.tar.gz"
# --owner/--group: no local user name inside the archive; files are root-owned on the cloud.
tar --force-local --owner=0 --group=0 --numeric-owner -czf "$ARCH" \
  -T "$TMPD/files.lst" -C "$TMPD" CODE_MANIFEST.sha256
SHA=$(sha256sum "$ARCH" | cut -c1-64)
SIZE=$(wc -c < "$ARCH" | tr -d ' ')
TOP=$(printf '%s\n' "${INCLUDE[@]}" | tr '\n' ' ')
vg_log "archive: $NFILES files, $SIZE bytes, code id ${CODE_ID:0:16}"
echo "local  archive sha256: $SHA  ($(basename "$ARCH"))"
if [ "$DRY_RUN" = 1 ]; then
  echo "files (first 40 of $NFILES):"
  head -n 40 "$TMPD/files.lst" | sed 's/^/  /'
fi

PRECHECK="$(vg_assign ROOT "$REMOTE_ROOT")
$(cat <<'EOF'
mkdir -p "$ROOT/.incoming" "$ROOT/state" || exit 4
cd "$ROOT"
echo "CODE_ID=$(sed -n 's/^code_id=//p' state/push.done 2>/dev/null)"
for f in state/*.running; do
  [ -e "$f" ] || continue
  pid=$(sed -n 's/^pid=//p' "$f")
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo "RUNNING=$(basename "$f" .running)"; fi
done
if command -v tmux >/dev/null 2>&1; then tmux ls 2>/dev/null | sed -n 's/^\(vgen-[^:]*\):.*/RUNNING=\1/p'; fi
exit 0
EOF
)"

unpack_script() {  # remote archive path
  vg_assign ROOT "$REMOTE_ROOT" ARCH "$1" SHA "$SHA" CODE_ID "$CODE_ID" STAMP "$STAMP" TOP "$TOP"
  cat <<'EOF'
set -eu
cd "$ROOT"
GOT=$(sha256sum "$ARCH" | cut -c1-64)
echo "remote archive sha256: $GOT"
[ "$GOT" = "$SHA" ] || { echo "ERROR: SHA-256 mismatch (local $SHA); archive kept at $ARCH" >&2; exit 5; }
STAGE=".incoming/$STAMP"
rm -rf "$STAGE"; mkdir -p "$STAGE"
tar -xzf "$ARCH" -C "$STAGE" --no-same-owner
( cd "$STAGE" && sha256sum -c --quiet CODE_MANIFEST.sha256 ) || { echo "ERROR: per-file check failed in $STAGE" >&2; exit 6; }
rm -rf .incoming/previous; mkdir -p .incoming/previous
for e in $TOP; do
  [ -e "$STAGE/$e" ] || continue
  if [ -e "$e" ]; then mkdir -p ".incoming/previous/$(dirname "$e")"; mv "$e" ".incoming/previous/$e"; fi
  mkdir -p "$(dirname "$e")"
  mv "$STAGE/$e" "$e"
done
mv -f "$STAGE/CODE_MANIFEST.sha256" CODE_MANIFEST.sha256
find deploy exp tools -name '*.sh' -exec chmod +x {} + 2>/dev/null || true
mkdir -p state
printf 'end=%s\narchive_sha256=%s\ncode_id=%s\n' "$(date '+%F %T %z')" "$GOT" "$CODE_ID" > state/push.done
rm -rf "$STAGE" "$ARCH"
echo "unpacked into $ROOT on $(hostname) (previous code in $ROOT/.incoming/previous)"
EOF
}

RC=0
for HOST in "${HOSTS[@]}"; do
  vg_log "=== push to $HOST:$REMOTE_ROOT ==="
  REMOTE_ARCH="$REMOTE_ROOT/.incoming/$(basename "$ARCH")"
  if [ "$DRY_RUN" = 1 ]; then
    vg_ssh_bash "$HOST" "pre-check (same code? jobs running?)" "$PRECHECK"
    vg_run scp "${VG_SSH_OPTS[@]}" -q "$ARCH" "$HOST:$REMOTE_ARCH"
    vg_ssh_bash "$HOST" "verify + unpack" "$(unpack_script "$REMOTE_ARCH")"
    continue
  fi
  OUT=$(vg_ssh_bash "$HOST" "pre-check (same code? jobs running?)" "$PRECHECK") || { vg_warn "cannot reach $HOST"; RC=1; continue; }
  RUNNING=$(printf '%s\n' "$OUT" | sed -n 's/^RUNNING=//p' | sort -u | tr '\n' ' ')
  if [ "$(printf '%s\n' "$OUT" | sed -n 's/^CODE_ID=//p')" = "$CODE_ID" ] && [ "$FORCE" != 1 ]; then
    vg_log "$HOST already has this code (code id ${CODE_ID:0:16}); nothing to do (--force pushes anyway)"
    continue
  fi
  if [ -n "$RUNNING" ] && [ "$FORCE" != 1 ]; then
    vg_warn "$HOST has running jobs: $RUNNING- not replacing code under them (stop them, or --force)"
    RC=1; continue
  fi
  vg_run scp "${VG_SSH_OPTS[@]}" -q "$ARCH" "$HOST:$REMOTE_ARCH" || { vg_warn "scp to $HOST failed"; RC=1; continue; }
  if vg_ssh_bash "$HOST" "verify + unpack" "$(unpack_script "$REMOTE_ARCH")"; then
    echo "local  archive sha256: $SHA"
  else
    vg_warn "unpack on $HOST failed"; RC=1
  fi
done
exit "$RC"

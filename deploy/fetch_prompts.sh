#!/usr/bin/env bash
# Download PartiPrompts.tsv (google-research/parti, Apache-2.0, 0.12 MB) into the shared storage and record
# its SHA-256 in prompts_manifest.json (next to the file and in <project>/env/).
#
#   bash deploy/fetch_prompts.sh [--dest DIR] [--verify-only] [--no-turbo] [--dry-run]
#
# The URL is pinned to a commit; the file is checked against the git blob SHA-1 and size that the GitHub
# API reports for that commit (looked up 2026-11-21; metadata only). Idempotent: a verified file is kept.
set -euo pipefail

DEPLOY_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
COMMIT=5a657978134374ce28973948331b319adef164bd      # main of google-research/parti (file unchanged since 2c99f66)
URL="https://raw.githubusercontent.com/google-research/parti/$COMMIT/PartiPrompts.tsv"
EXPECT_BLOB=f96e7125a02e48976736179a667b080ba81539fb  # git blob SHA-1 of PartiPrompts.tsv at that commit
EXPECT_SIZE=123107

# shellcheck disable=SC1091
. "$DEPLOY_DIR/env.sh"
DEST="$VGEN_PROJECT_SHARE/data"     # = PARTI_TSV directory in exp/queue.env.example
VERIFY_ONLY=0
TURBO=1
DRY_RUN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dest) DEST=$2; shift ;;
    --verify-only) VERIFY_ONLY=1 ;;
    --no-turbo) TURBO=0 ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
FILE="$DEST/PartiPrompts.tsv"
MANIFEST="$DEST/prompts_manifest.json"

blob_sha1() { { printf 'blob %s\0' "$(wc -c < "$1" | tr -d ' ')"; cat "$1"; } | sha1sum | cut -d' ' -f1; }
check() {  # file -> 0 if size and git blob SHA-1 match
  [ -f "$1" ] && [ "$(wc -c < "$1" | tr -d ' ')" = "$EXPECT_SIZE" ] && [ "$(blob_sha1 "$1")" = "$EXPECT_BLOB" ]
}

if [ "$DRY_RUN" = 1 ]; then
  echo "(dry run) target $FILE"
  echo "+ source /etc/network_turbo   # if present and --no-turbo not given"
  echo "+ curl -fL --retry 3 -o $FILE.part $URL"
  echo "+ check size $EXPECT_SIZE and git blob SHA-1 $EXPECT_BLOB; write $MANIFEST and \$VGEN_ROOT/env/prompts_manifest.json"
  exit 0
fi

mkdir -p "$DEST"
if check "$FILE"; then
  echo "PartiPrompts.tsv already present and verified: $FILE"
elif [ "$VERIFY_ONLY" = 1 ]; then
  echo "ERROR: $FILE missing or not matching (size $EXPECT_SIZE, git blob $EXPECT_BLOB)" >&2
  exit 1
else
  if [ "$TURBO" = 1 ] && [ -r /etc/network_turbo ]; then
    set +u
    # shellcheck disable=SC1091
    . /etc/network_turbo
    set -u
  fi
  echo "+ curl -fL --retry 3 -o $FILE.part $URL"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 --connect-timeout 30 -o "$FILE.part" "$URL"
  else
    wget -q -O "$FILE.part" "$URL"
  fi
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY
  if ! check "$FILE.part"; then
    mv -f "$FILE.part" "$FILE.bad"
    echo "ERROR: downloaded file does not match (kept as $FILE.bad for inspection)" >&2
    exit 1
  fi
  mv -f "$FILE.part" "$FILE"
fi

SHA=$(sha256sum "$FILE" | cut -d' ' -f1)
ROWS=$(($(wc -l < "$FILE") - 1))
mkdir -p "$VGEN_ROOT/env"
cat > "$MANIFEST" <<EOF
{
 "file": "$FILE",
 "source_url": "$URL",
 "repo": "google-research/parti",
 "commit": "$COMMIT",
 "license": "Apache-2.0",
 "size": $EXPECT_SIZE,
 "git_blob_sha1": "$EXPECT_BLOB",
 "sha256": "$SHA",
 "data_rows": $ROWS,
 "verified": true,
 "checked_at": "$(date '+%Y-%m-%dT%H:%M:%S%z')",
 "host": "$(hostname)"
}
EOF
cp "$MANIFEST" "$VGEN_ROOT/env/prompts_manifest.json"
echo "PartiPrompts.tsv OK: sha256 $SHA, $ROWS rows; manifest $MANIFEST"

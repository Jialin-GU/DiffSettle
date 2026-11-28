#!/usr/bin/env bash
# Shared functions of exp/queue_A.sh and exp/queue_B.sh (sourced, not run). See docs/RUNNERS.md.
#
# Every stage:
#   * is skipped when its marker  <RESULTS>/queue/markers/<stage>__<MACHINE>.done  exists (resume; --force with
#     --only clears the markers of the selected stages first);
#   * first waits for its dependencies (markers of either machine, or "ref:<model>" = machine A's gate reference);
#     a dependency that reports .failed / .blocked, a wait longer than WAIT_TIMEOUT_H, or a machine whose code digest
#     differs from ours blocks the stage;
#   * runs its command up to RETRIES times (the runners resume inside a stage; exit code 3 = refused, 4 = wrong
#     environment: no retry);
#   * logs every output line with a timestamp to <RESULTS>/queue/logs/<MACHINE>/<stage>.log and the queue log.
# A failed or blocked stage does not stop the queue: later stages that do not depend on it still run.

q_usage() {
  cat <<'EOF'
usage: bash exp/queue_<A|B>.sh [--env FILE] [--dry-run] [--shutdown] [--only s1,s2 [--force]] [--skip s1,s2] [--stub]
  --env FILE   configuration (default: exp/queue.env; template exp/queue.env.example)
  --dry-run    print the plan (stages, dependencies, commands, marker status) and exit; changes nothing
  --shutdown   call /usr/bin/shutdown at the end -- only if no stage failed or was blocked (and, on A, the package
               stage is done); same as SHUTDOWN=1 in the env file
  --only LIST  run only these stages (comma-separated; a partial run writes no queue_end marker)
  --force      with --only: clear the .done markers of those stages first, so they run again (units still resume)
  --skip LIST  run all stages but these
  --stub       orchestration rehearsal: markers, waits, logs and packaging are real, runner commands are not run
EOF
}

q_init() {
  Q_EXPECT="$1"; shift
  Q_ENV=""; Q_DRY=0; Q_STUB=0; Q_SHUTDOWN_FLAG=0; Q_ONLY=""; Q_SKIP=""; Q_FORCE=0
  while [ $# -gt 0 ]; do
    case "$1" in
      --env) Q_ENV="$2"; shift 2 ;;
      --dry-run|--plan) Q_DRY=1; shift ;;
      --stub) Q_STUB=1; shift ;;
      --shutdown) Q_SHUTDOWN_FLAG=1; shift ;;
      --only) Q_ONLY="$2"; shift 2 ;;
      --skip) Q_SKIP="$2"; shift 2 ;;
      --force) Q_FORCE=1; shift ;;
      -h|--help) q_usage; exit 0 ;;
      *) echo "unknown argument: $1" >&2; q_usage >&2; exit 2 ;;
    esac
  done
  if [ "$Q_FORCE" = 1 ] && [ -z "$Q_ONLY" ]; then
    echo "--force needs --only (it re-runs the named stages only)" >&2; exit 2
  fi
  Q_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  [ -n "$Q_ENV" ] || Q_ENV="$Q_HERE/queue.env"
  if [ ! -f "$Q_ENV" ]; then
    echo "env file $Q_ENV not found (copy exp/queue.env.example to exp/queue.env and edit it)" >&2; exit 2
  fi
  set -a
  # shellcheck disable=SC1090
  . "$Q_ENV"
  set +a
  : "${SHARE:?SHARE must be set in $Q_ENV}"
  : "${RESULTS:=$SHARE/results}"
  : "${REPO:=$(cd "$Q_HERE/.." && pwd)}"
  : "${PYTHON:=python}"
  : "${PARTI_TSV:=$SHARE/data/PartiPrompts.tsv}"
  : "${WAIT_TIMEOUT_H:=48}"
  : "${POLL_S:=60}"
  : "${RETRIES:=2}"
  : "${SHUTDOWN:=0}"
  : "${PACKAGE_FULL:=1}"
  : "${VGEN_GATE_VAE_DEVICE:=cuda}"  # PREREG_ADDENDUM 0 / GATE_DEVIATIONS D2: decode on the producing GPU
  : "${VGEN_CLIP_PATH:=}"
  export RESULTS REPO PYTHON PARTI_TSV VGEN_GATE_VAE_DEVICE VGEN_CLIP_PATH PYTHONUNBUFFERED=1
  if [ "${MACHINE:-}" != "$Q_EXPECT" ]; then
    echo "MACHINE=${MACHINE:-<unset>} in $Q_ENV, but this is queue_$Q_EXPECT.sh" >&2; exit 2
  fi
  Q_OTHER=$([ "$MACHINE" = A ] && echo B || echo A)
  read -r -a PY <<< "$PYTHON"
  Q_MARK="$RESULTS/queue/markers"
  Q_LOGDIR="$RESULTS/queue/logs/$MACHINE"
  Q_LOG="$RESULTS/queue/logs/queue_$MACHINE.log"
  Q_RC=0; Q_FAILED=(); Q_BLOCKED=(); Q_STAGES=0
  cd "$REPO" || { echo "REPO=$REPO not found" >&2; exit 2; }
  if [ "$Q_DRY" = 1 ]; then
    q_plan_header
    return 0
  fi
  mkdir -p "$Q_MARK" "$Q_LOGDIR" || exit 2
  if command -v flock >/dev/null 2>&1; then  # one queue per machine (lock on local disk)
    exec 9>"${TMPDIR:-/tmp}/vgen_queue_$MACHINE.lock"
    flock -n 9 || { echo "another queue_$MACHINE.sh is already running on this machine" >&2; exit 2; }
  fi
  trap 'q_log "INTERRUPTED (signal); no shutdown"; exit 130' INT TERM
  # Code digest of vgen/*.py, exp/*.py, exp/*.sh: both machines must run the same code (checked at every
  # cross-machine dependency).
  Q_CODE=$("${PY[@]}" exp/common.py code-digest 2>/dev/null | tail -n 1)
  if [ "${#Q_CODE}" != 64 ]; then echo "cannot compute the code digest with $PYTHON (exp/common.py code-digest)" >&2; exit 2; fi
  printf '%s %s %s\n' "$Q_CODE" "$(hostname)" "$(date '+%Y-%m-%dT%H:%M:%S%z')" > "$Q_MARK/code__$MACHINE.digest.part$$" \
    && mv -f "$Q_MARK/code__$MACHINE.digest.part$$" "$Q_MARK/code__$MACHINE.digest"
  q_log "queue start: env=$Q_ENV results=$RESULTS repo=$REPO python=$PYTHON stub=$Q_STUB code=$Q_CODE" \
        "gate_vae=$VGEN_GATE_VAE_DEVICE shutdown=$([ "$Q_SHUTDOWN_FLAG" = 1 ] && echo 1 || echo "$SHUTDOWN")" \
        "only=${Q_ONLY:-<all>} skip=${Q_SKIP:-<none>} force=$Q_FORCE"
  if [ -z "$Q_ONLY" ]; then
    # A full run is starting: an end marker of an earlier run must not tell the other machine we are finished.
    rm -f "$Q_MARK/queue_end__$MACHINE.done"
  fi
}

q_plan_header() {
  echo "== plan for machine $MACHINE (dry run: nothing is executed or written) =="
  echo "env file      : $Q_ENV"
  echo "results root  : $RESULTS"
  echo "repo / python : $REPO / $PYTHON"
  echo "PartiPrompts  : $PARTI_TSV"
  echo "HF cache      : HF_HOME=${HF_HOME:-<default>} HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-<unset>}"
  echo "CLIP path     : ${VGEN_CLIP_PATH:-<none: score falls back to the pinned HF snapshot>}"
  echo "gate VAE      : VGEN_GATE_VAE_DEVICE=$VGEN_GATE_VAE_DEVICE"
  echo "CUDA alloc    : PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-<unset>}"
  echo "waits         : timeout ${WAIT_TIMEOUT_H} h, poll ${POLL_S} s; retries ${RETRIES}"
  echo "shutdown      : $([ "$Q_SHUTDOWN_FLAG" = 1 ] && echo "yes (--shutdown)" || ([ "$SHUTDOWN" = 1 ] && echo "yes (SHUTDOWN=1)" || echo no)) (only if every stage succeeded)"
  echo "package full  : PACKAGE_FULL=$PACKAGE_FULL"
  [ "$Q_FORCE" = 1 ] && echo "force         : the .done markers of [$Q_ONLY] would be cleared first"
  echo
  printf '%-4s %-9s %-18s %-44s %s\n' "#" "status" "stage" "waits for" "command"
}

q_ts() { while IFS= read -r line || [ -n "$line" ]; do printf '%(%Y-%m-%d %H:%M:%S)T %s\n' -1 "$line"; done; }

q_log() {
  local line
  line="$(date '+%Y-%m-%d %H:%M:%S') [queue $MACHINE] $*"
  echo "$line"
  [ "$Q_DRY" = 1 ] || echo "$line" >> "$Q_LOG"
}

q_state() {  # marker name -> done | failed | blocked | pending
  if [ -f "$Q_MARK/$1.done" ]; then echo done
  elif [ -f "$Q_MARK/$1.failed" ]; then echo failed
  elif [ -f "$Q_MARK/$1.blocked" ]; then echo blocked
  else echo pending; fi
}

q_mark() {  # name status info
  local f="$Q_MARK/$1.$2"
  printf '{"marker": "%s", "status": "%s", "machine": "%s", "host": "%s", "time": "%s", "info": "%s"}\n' \
    "$1" "$2" "$MACHINE" "$(hostname)" "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$3" > "$f.part$$" \
    && { mv -f "$f.part$$" "$f" || { cp -f "$f.part$$" "$f"; rm -f "$f.part$$"; }; }
  if [ "$2" = done ]; then rm -f "$Q_MARK/$1.failed" "$Q_MARK/$1.blocked"; fi
}

q_selected() {
  if [ -n "$Q_ONLY" ] && [[ ",$Q_ONLY," != *",$1,"* ]]; then return 1; fi
  if [ -n "$Q_SKIP" ] && [[ ",$Q_SKIP," == *",$1,"* ]]; then return 1; fi
  return 0
}

q_code_ok() {  # machine -> 0 if its code digest equals ours, 1 if it differs, 2 if it has not written one yet
  local f="$Q_MARK/code__$1.digest" theirs
  [ -f "$f" ] || return 2
  theirs=$(cut -d' ' -f1 < "$f")
  [ "$theirs" = "$Q_CODE" ] && return 0
  q_log "CODE MISMATCH: machine $1 runs code $theirs, this machine $Q_CODE (copy the same exp/ and vgen/ to both)"
  return 1
}

q_wait() {  # dependency token: <stage>__<machine> or ref:<model>
  local dep="$1" t0=$SECONDS last=-100000 limit owner vfails=0 rc
  limit=$(awk -v h="$WAIT_TIMEOUT_H" 'BEGIN { printf "%d", h * 3600 }')
  case "$dep" in ref:*) owner=A ;; *__A) owner=A ;; *__B) owner=B ;; *) owner="" ;; esac
  while :; do
    local ready=0
    case "$dep" in
      ref:*)
        local model="${dep#ref:}"
        if [ "$Q_STUB" = 1 ]; then
          [ "$(q_state "gate_${model}__A")" = done ] && ready=1
        elif "${PY[@]}" exp/common.py gate-ref-ready --gate-out "$RESULTS/gate" --model "$model" >/dev/null 2>&1; then
          "${PY[@]}" exp/common.py gate-ref-ready --gate-out "$RESULTS/gate" --model "$model" --verify 2>&1 | q_ts \
            | tee -a "$Q_LOG"
          if [ "${PIPESTATUS[0]}" = 0 ]; then
            ready=1
          else  # files can still be in flight on a network file system: retry a few times a poll apart
            vfails=$((vfails + 1))
            q_log "gate reference for $model is complete but does not verify (attempt $vfails/3)"
            [ "$vfails" -ge 3 ] && return 1
          fi
        fi
        case "$(q_state "gate_${model}__A")" in failed|blocked) q_log "machine A's gate_$model stage failed"; return 1 ;; esac
        ;;
      *)
        case "$(q_state "$dep")" in
          done) ready=1 ;;
          failed|blocked) q_log "dependency $dep reports $(q_state "$dep")"; return 1 ;;
        esac
        ;;
    esac
    if [ "$ready" = 1 ]; then
      [ -z "$owner" ] || [ "$owner" = "$MACHINE" ] && return 0
      q_code_ok "$owner"; rc=$?
      [ "$rc" = 0 ] && return 0
      [ "$rc" = 1 ] && return 1
      [ $((SECONDS - last)) -ge 1800 ] && { q_log "$dep is ready but machine $owner has no code digest yet"; last=$SECONDS; }
    fi
    if [ $((SECONDS - t0)) -ge "$limit" ]; then q_log "TIMEOUT after ${WAIT_TIMEOUT_H} h waiting for $dep"; return 1; fi
    if [ $((SECONDS - last)) -ge 1800 ]; then q_log "waiting for $dep ..."; last=$SECONDS; fi
    sleep "$POLL_S"
  done
}

# q_stage NAME DEPS -- COMMAND...   (DEPS: comma-separated tokens, or - for none)
q_stage() {
  local name="$1" deps="$2"; shift 2; [ "${1:-}" = "--" ] && shift
  local marker="${name}__$MACHINE" dep attempt rc t0
  Q_STAGES=$((Q_STAGES + 1))
  q_selected "$name" || return 0
  if [ "$Q_DRY" = 1 ]; then
    printf '%-4s %-9s %-18s %-44s %s\n' "$Q_STAGES" "$(q_state "$marker")" "$name" "$deps" "$*"
    return 0
  fi
  if [ "$Q_FORCE" = 1 ] && [ -f "$Q_MARK/$marker.done" ]; then
    rm -f "$Q_MARK/$marker.done"; q_log "force: cleared $marker.done"
  fi
  if [ "$(q_state "$marker")" = done ]; then q_log "skip $name (marker done)"; return 0; fi
  rm -f "$Q_MARK/$marker.failed" "$Q_MARK/$marker.blocked"  # a fresh attempt: others must not give up on it
  if [ "$deps" != "-" ]; then
    for dep in ${deps//,/ }; do
      if ! q_wait "$dep"; then
        q_log "BLOCKED $name (dependency $dep)"; q_mark "$marker" blocked "dependency $dep"
        Q_BLOCKED+=("$name"); Q_RC=1; return 1
      fi
    done
  fi
  attempt=1; t0=$SECONDS
  while :; do
    q_log "START $name (attempt $attempt/$RETRIES): $*"
    if [ "$Q_STUB" = 1 ] && ! declare -F "$1" >/dev/null; then
      echo "[stub] would run: $*" | q_ts >> "$Q_LOGDIR/$name.log"; rc=0
    else
      "$@" 2>&1 | q_ts | tee -a "$Q_LOGDIR/$name.log"
      rc=${PIPESTATUS[0]}
    fi
    [ "$rc" = 0 ] && break
    q_log "FAIL $name exit=$rc (attempt $attempt/$RETRIES)"
    if [ "$rc" = 3 ] || [ "$rc" = 4 ] || [ "$attempt" -ge "$RETRIES" ]; then break; fi
    attempt=$((attempt + 1)); sleep 10
  done
  if [ "$rc" = 0 ]; then
    q_mark "$marker" done "secs=$((SECONDS - t0)) attempts=$attempt"; q_log "DONE $name in $((SECONDS - t0)) s"
  else
    q_mark "$marker" failed "exit=$rc attempts=$attempt"; Q_FAILED+=("$name"); Q_RC=1
  fi
  return "$rc"
}

# Files of the package, NUL-separated, as paths relative to the share root (results/...). A takes the whole tree (it
# packages last, after B's queue end); B takes only what B wrote. This machine's live logs (the queue log and the
# package stage's log, still being written) are left out and copied next to the package by q_finish.
q_package_list() {
  local base="$1" out="$2" p
  local live1="$base/queue/logs/queue_$MACHINE.log" live2="$base/queue/logs/$MACHINE/package.log"
  local -a paths=()
  if [ "$MACHINE" = A ]; then
    paths=("$base")
  else
    shopt -s nullglob
    for p in "$base"/prompts "$base"/smoke/B "$base"/smoke/logs/B.* \
             "$base"/gate/*/units/benign__*__B9__*.json "$base"/gate/*/units/benign__*__B10__*.json \
             "$base"/gate/*/units/oom__benign__*__B9.json "$base"/gate/*/units/oom__benign__*__B10.json \
             "$base"/gate/*/log_B.txt "$base"/gate/*/env_B*.json \
             "$base"/e3/traj/*/B "$base"/e3/verify/*/B_verifies_* "$base"/e3/logs/B.* "$base"/e3/env/B__* \
             "$base"/e2/traj/*/B-* "$base"/e2/verify/*/B-* "$base"/e2/e2b/verify/B-* "$base"/e2/logs/B.* \
             "$base"/e2/env/B__* "$base"/e4/verify/B "$base"/e4/logs/B.* "$base"/e4/env/B__* \
             "$base"/queue/markers/*__B.* "$base"/queue/markers/code__B.digest "$base"/queue/logs/B; do
      paths+=("$p")
    done
    shopt -u nullglob
  fi
  [ "${#paths[@]}" -gt 0 ] || { : > "$out"; return 0; }
  find "${paths[@]}" -type f ! -name '*.tmp*' ! -name '*.part*' ! -path "$live1" ! -path "$live2" -print0 \
    | LC_ALL=C sort -z -u > "$out"
}

# Package into <SHARE>/packages/<MACHINE>/: a light tar.gz (no trajectories), optionally a full tar, a SHA-256 manifest
# of exactly the files in the full list (hashed after the tar was written), and the SHA-256 of the archives.
q_package() {
  local pkg="$SHARE/packages/$MACHINE" base parent rc
  base="$(basename "$RESULTS")"; parent="$(dirname "$RESULTS")"
  mkdir -p "$pkg" || return 1
  ( cd "$parent" && q_package_list "$base" "$pkg/files0.part" ) || return 1
  tr '\0' '\n' < "$pkg/files0.part" | grep -v '\.npy$' | tr '\n' '\0' > "$pkg/files0_light.part"
  echo "$(tr -cd '\0' < "$pkg/files0.part" | wc -c) files in the package ($MACHINE: $([ "$MACHINE" = A ] && echo 'whole results tree' || echo "B's own outputs"))"
  echo "light archive (everything except *.npy) ..."
  tar --force-local -czf "$pkg/results_light_$MACHINE.tar.gz.part" -C "$parent" --null -T "$pkg/files0_light.part"
  rc=$?; [ "$rc" -le 1 ] || return 1  # 1 = a file changed while being read (the other machine still writes)
  mv -f "$pkg/results_light_$MACHINE.tar.gz.part" "$pkg/results_light_$MACHINE.tar.gz"
  rm -f "$pkg/results_full_$MACHINE.tar"
  if [ "$PACKAGE_FULL" = 1 ]; then
    echo "full archive (with trajectories) ..."
    tar --force-local -cf "$pkg/results_full_$MACHINE.tar.part" -C "$parent" --null -T "$pkg/files0.part"
    rc=$?; [ "$rc" -le 1 ] || return 1
    mv -f "$pkg/results_full_$MACHINE.tar.part" "$pkg/results_full_$MACHINE.tar"
  fi
  echo "manifest (hashed after the archives were written) ..."
  ( cd "$parent" && xargs -0 -r sha256sum < "$pkg/files0.part" ) > "$pkg/MANIFEST_$MACHINE.sha256.part" || return 1
  mv -f "$pkg/MANIFEST_$MACHINE.sha256.part" "$pkg/MANIFEST_$MACHINE.sha256"
  rm -f "$pkg/files0.part" "$pkg/files0_light.part"
  ( cd "$pkg" && sha256sum "MANIFEST_$MACHINE.sha256" results_*_"$MACHINE".tar* > "ARCHIVES_$MACHINE.sha256" ) || return 1
  cat "$pkg/ARCHIVES_$MACHINE.sha256"
  du -sh "$pkg"/* 2>/dev/null
  echo "pull back (local Git Bash): scp -r <host>:$SHARE/packages ./results/cloud_packages"
}

q_finish() {
  local shut=0 why=""
  if [ "$Q_DRY" = 1 ]; then echo; echo "(dry run: nothing executed)"; exit 0; fi
  q_log "queue end: failed=[${Q_FAILED[*]}] blocked=[${Q_BLOCKED[*]}]"
  if [ -n "$Q_ONLY" ]; then
    # Partial run (e.g. --only smoke): only the stage markers count; the other machine must not take this
    # for the end of the whole queue (machine A's package stage waits for queue_end__B).
    q_log "partial run (--only $Q_ONLY): queue_end__$MACHINE not written"
  else
    q_mark "queue_end__$MACHINE" done "failed=${Q_FAILED[*]} blocked=${Q_BLOCKED[*]} skipped=${Q_SKIP}"
  fi
  if [ -d "$SHARE/packages/$MACHINE" ]; then  # the live logs left out of the archives, copied as they are now
    cp -f "$Q_LOG" "$SHARE/packages/$MACHINE/queue_$MACHINE.final.log" 2>/dev/null
    [ -f "$Q_LOGDIR/package.log" ] && cp -f "$Q_LOGDIR/package.log" "$SHARE/packages/$MACHINE/package_$MACHINE.final.log"
  fi
  { [ "$Q_SHUTDOWN_FLAG" = 1 ] || [ "$SHUTDOWN" = 1 ]; } && shut=1
  if [ "$shut" = 1 ]; then
    [ "$Q_RC" = 0 ] || why="a stage failed or was blocked (failed=[${Q_FAILED[*]}] blocked=[${Q_BLOCKED[*]}])"
    if [ -z "$why" ] && [ "$MACHINE" = A ] && [ "$(q_state package__A)" != done ]; then why="the package stage is not done"; fi
    if [ -n "$why" ]; then
      q_log "NOT shutting down: $why -- the machine stays up for inspection (it is still billed)"
    elif [ "$Q_STUB" = 1 ]; then q_log "(stub) would call /usr/bin/shutdown"
    else q_log "calling /usr/bin/shutdown"; sync; /usr/bin/shutdown; fi
  fi
  exit "$Q_RC"
}

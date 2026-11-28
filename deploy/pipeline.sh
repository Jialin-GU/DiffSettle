#!/usr/bin/env bash
# One entry point for the cloud runs, run from Windows Git Bash in the project folder.
#
#   bash deploy/pipeline.sh <stage> [a|b|both] [--dry-run] [--force] [--wait] [options]
#
# Stages, in order (each can be run on its own; each is idempotent: a stage that is done or running is not
# started again, --force re-runs it; --dry-run prints exactly what would run and contacts no machine):
#   push           queue-env, then pack the code and copy it to the machine(s)           (local -> A, B)
#   setup          pinned Python env (deploy/setup_env.sh); no-GPU mode is fine         job "setup"
#   fs-check       is /root/autodl-fs shared by A and B? (writes a probe on A, looks on B)
#   download       models + PartiPrompts (deploy/download_models.sh, fetch_prompts.sh)  job "download"
#   verify         GPU, driver, CUDA, versions, timed UNet steps -> env/verify.json      job "verify" (GPU mode)
#   smoke          E0: exp/queue_<M>.sh --only smoke (W2)                               job "smoke"  (GPU mode)
#   start-queues   exp/queue_A.sh on A and exp/queue_B.sh on B (W2)                     job "queue"
#   status         stage markers, running jobs and log tails on both machines (read-only)
#   pull           results back into results/cloud/<machine>/<timestamp>/ (--light first)
#   shutdown-check checklist of what still runs or bills (read-only; never calls any AutoDL API)
# Helpers:
#   queue-env      write deploy/queue_A.env, deploy/queue_B.env from exp/queue.env.example + W3 layout
#   queue-plan     W2's own plan: exp/queue_<M>.sh --dry-run on the machine (read-only)
#   relay a2b|b2a [paths]  copy files between machines through this PC (only if the storage is not shared)
#
# Options: --wait (poll a started job until it ends), --light (pull), -n N (status log lines),
#          --allow-unfrozen (start queues before docs/PREREG_ADDENDUM.sha256 exists), -v (print remote scripts).
# Settings: deploy/pipeline.env (copy deploy/pipeline.env.example). Machines: ~/.ssh/config hosts vgen-a, vgen-b.
set -euo pipefail
# shellcheck disable=SC1091
. "$(dirname "${BASH_SOURCE[0]}")/lib_local.sh"

: "${SHARED_FS:=}"
: "${SETUP_ARGS:=}"
: "${DL_ARGS_A:=}"
: "${DL_ARGS_B:=}"
: "${VERIFY_ARGS:=--all-dtypes}"
: "${QUEUE_ENV_A:=deploy/queue_A.env}"
: "${QUEUE_ENV_B:=deploy/queue_B.env}"
: "${QUEUE_ENV_EXTRA_A:=}"
: "${QUEUE_ENV_EXTRA_B:=}"
: "${AUTO_SHUTDOWN_B:=0}"
: "${RELAY_A2B:=}"
: "${RELAY_B2A:=}"
# W2 runner commands (exp/queue_A.sh, exp/queue_B.sh; see docs/RUNNERS.md once W2 has written it).
: "${SMOKE_CMD_A:=bash exp/queue_A.sh --env $QUEUE_ENV_A --only smoke}"
: "${SMOKE_CMD_B:=bash exp/queue_B.sh --env $QUEUE_ENV_B --only smoke}"
: "${QUEUE_CMD_A:=bash exp/queue_A.sh --env $QUEUE_ENV_A}"
: "${QUEUE_CMD_B:=bash exp/queue_B.sh --env $QUEUE_ENV_B$([ "$AUTO_SHUTDOWN_B" = 1 ] && echo ' --shutdown')}"

usage() { sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'; }
STAGE=${1:-}
[ -n "$STAGE" ] || { usage; exit 2; }
shift
TARGET=both FORCE=0 WAIT=0 LIGHT=0 LINES=8 ALLOW_UNFROZEN=0
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    a|A) TARGET=A ;;
    b|B) TARGET=B ;;
    both|all) TARGET=both ;;
    a2b|b2a) TARGET=$1 ;;
    --dry-run) DRY_RUN=1 ;;
    --force) FORCE=1 ;;
    --wait) WAIT=1 ;;
    --light) LIGHT=1 ;;
    -n) LINES=$2; shift ;;
    --allow-unfrozen) ALLOW_UNFROZEN=1 ;;
    -v|--verbose) VERBOSE=1 ;;
    -h|--help) usage; exit 0 ;;
    -*) vg_die "unknown option: $1" ;;
    *) EXTRA+=("$1") ;;
  esac
  shift
done
export DRY_RUN VERBOSE
cd "$VG_PROJECT_ROOT"
machines() { case "$TARGET" in A) echo A ;; B) echo B ;; *) echo A B ;; esac; }
COMMON=()
[ "$DRY_RUN" = 1 ] && COMMON+=(--dry-run)
[ "$FORCE" = 1 ] && COMMON+=(--force)

shared_fs() {  # yes | no | unknown (pipeline.env SHARED_FS wins over the fs-check result)
  case "$SHARED_FS" in yes|no) echo "$SHARED_FS"; return ;; esac
  if [ -f "$VG_LOCAL_STATE/shared_fs" ]; then cat "$VG_LOCAL_STATE/shared_fs"; else echo unknown; fi
}

# Local guard: the frozen gate and the frozen pre-registration must be intact before experiment runs.
check_frozen() {  # strict(1) | warn(0)
  local strict=$1 ok=1 want got
  want=$(grep -oE '[0-9a-f]{64}' GATE.sha256 2>/dev/null | head -n 1 || true)
  got=$(sha256sum GATE.md | cut -c1-64)
  if [ -z "$want" ] || [ "$want" != "$got" ]; then vg_warn "GATE.md does not match GATE.sha256"; ok=0; fi
  if [ ! -f docs/PREREG_ADDENDUM.sha256 ]; then
    vg_warn "docs/PREREG_ADDENDUM.sha256 missing: the pre-registration addendum is not frozen yet"; ok=0
  else
    want=$(grep -oE '[0-9a-f]{64}' docs/PREREG_ADDENDUM.sha256 | head -n 1 || true)
    got=$(sha256sum docs/PREREG_ADDENDUM.md | cut -c1-64)
    [ "$want" = "$got" ] || { vg_warn "docs/PREREG_ADDENDUM.md does not match its .sha256"; ok=0; }
  fi
  [ "$ok" = 1 ] && return 0
  if [ "$strict" = 1 ] && [ "$ALLOW_UNFROZEN" != 1 ] && [ "$DRY_RUN" = 1 ]; then
    vg_warn "(dry run) a real run would stop here: freeze first (or --allow-unfrozen)"; return 0
  fi
  if [ "$strict" = 1 ] && [ "$ALLOW_UNFROZEN" != 1 ]; then
    vg_die "freeze first (or pass --allow-unfrozen if the user decided so)"
  fi
  vg_warn "continuing although not frozen"
}

need_file() { [ -f "$1" ] || vg_die "$1 not found locally ($2)"; }

# Start one job stage on one machine: skip if running or done (unless --force), check prerequisites.
job_stage() {  # machine job command prereq...
  local m=$1 job=$2 cmd=$3 host st p ps
  shift 3
  host=$(vg_host_of "$m")
  vg_log "[$m $host] stage $job: $cmd"
  if [ "$DRY_RUN" = 1 ]; then
    echo "  (dry run) would read the state of '$job'${*:+ and of the prerequisites: $*}; start only if not done/running:" >&2
    vg_job_states "$host" "$job" "$@"
    vg_job_start "$host" "$m" "$job" "$cmd"
    [ "$WAIT" = 1 ] && vg_job_wait "$host" "$job"
    return 0
  fi
  st=$(vg_job_state "$host" "$job") || { vg_warn "cannot reach $host"; return 1; }
  case "$st" in
    running*) vg_log "[$m] $job is already running ($st)"; [ "$WAIT" = 1 ] && vg_job_wait "$host" "$job"; return 0 ;;
    done*) if [ "$FORCE" != 1 ]; then vg_log "[$m] $job already done ($st); --force runs it again"; return 0; fi ;;
  esac
  for p in "$@"; do
    ps=$(VG_TRACE=0 vg_job_state "$host" "$p") || ps=unknown
    case "$ps" in
      done*) ;;
      *) if [ "$FORCE" = 1 ]; then vg_warn "[$m] prerequisite $p is '$ps' (continuing: --force)"
         else vg_warn "[$m] prerequisite $p is '$ps'; run that stage first (or --force)"; return 1; fi ;;
    esac
  done
  vg_job_start "$host" "$m" "$job" "$cmd" || return 1
  if [ "$WAIT" = 1 ]; then vg_job_wait "$host" "$job"; fi
}

# ---------------------------------------------------------------------------------------------------
st_queue_env() {
  local ex=exp/queue.env.example m out tmp extra full
  if [ ! -f "$ex" ]; then vg_warn "$ex not found (W2); queue env files not generated"; return 0; fi
  for m in A B; do
    out="$VG_DEPLOY_DIR/queue_$m.env"
    extra=QUEUE_ENV_EXTRA_$m; full=1; [ "$m" = B ] && full=0
    tmp=$(mktemp)
    {
      echo "# GENERATED by 'deploy/pipeline.sh queue-env' from $ex - do not edit; put changes in"
      echo "# deploy/pipeline.env (QUEUE_ENV_EXTRA_$m) and run the stage again."
      echo
      cat "$ex"
      echo
      echo "# --- W3 layout (deploy/env.sh) -------------------------------------------------------------"
      echo "MACHINE=$m"
      echo "SHARE=$REMOTE_PROJECT_SHARE"
      echo "RESULTS=\"\$SHARE/results\""
      echo "REPO=$REMOTE_ROOT"
      echo "HF_HOME=$REMOTE_HF_HOME"
      echo "HF_HUB_OFFLINE=1"
      echo "PARTI_TSV=\"\$SHARE/data/PartiPrompts.tsv\""
      echo "VGEN_CLIP_PATH=\"\$SHARE/models/clip-vit-large-patch14\""
      echo "PACKAGE_FULL=$full"
      if [ -n "${!extra}" ]; then echo "# --- QUEUE_ENV_EXTRA_$m from deploy/pipeline.env ---"; printf '%s\n' "${!extra}"; fi
    } > "$tmp"
    if [ -f "$out" ] && cmp -s "$tmp" "$out"; then
      vg_log "queue env $out up to date"; rm -f "$tmp"
    elif [ "$DRY_RUN" = 1 ]; then
      echo "+ (dry run) would write $out:" >&2; tail -n 12 "$tmp" | sed 's/^/    | /' >&2; rm -f "$tmp"
    else
      mv "$tmp" "$out"; vg_log "wrote $out"
    fi
  done
}

st_push() {
  st_queue_env
  local hosts=() m
  for m in $(machines); do hosts+=("$(vg_host_of "$m")"); done
  vg_run_always bash "$VG_DEPLOY_DIR/push_code.sh" ${COMMON[@]+"${COMMON[@]}"} "${hosts[@]}"
}

st_setup() {
  local m rc=0
  for m in $(machines); do job_stage "$m" setup "bash deploy/setup_env.sh $SETUP_ARGS" push || rc=1; done
  return "$rc"
}

st_fs_check() {
  local token script_a script_b out
  token="probe-$(date +%Y%m%d-%H%M%S)-$RANDOM"
  script_a="$(vg_assign SHARE "$REMOTE_SHARE" TOKEN "$token")
$(cat <<'EOF'
mountpoint -q "$SHARE" 2>/dev/null && echo "MOUNT=yes" || echo "MOUNT=no (or mountpoint missing)"
df -hP "$SHARE" 2>/dev/null | awk 'NR == 2 { print "DF=" $1 " " $2 " used " $3 }'
mkdir -p "$SHARE/.vgen_probe" && echo "$TOKEN $(hostname)" > "$SHARE/.vgen_probe/$TOKEN" && echo "WROTE=yes"
EOF
)"
  script_b="$(vg_assign SHARE "$REMOTE_SHARE" TOKEN "$token")
$(cat <<'EOF'
df -hP "$SHARE" 2>/dev/null | awk 'NR == 2 { print "DF=" $1 " " $2 " used " $3 }'
for i in 1 2 3 4 5 6; do
  if [ -f "$SHARE/.vgen_probe/$TOKEN" ]; then echo "SEEN=yes $(cat "$SHARE/.vgen_probe/$TOKEN")"; exit 0; fi
  sleep 5
done
echo "SEEN=no"
EOF
)"
  vg_log "fs-check: write $REMOTE_SHARE/.vgen_probe/$token on $HOST_A, look for it on $HOST_B"
  if [ "$DRY_RUN" = 1 ]; then
    vg_ssh_bash "$HOST_A" "fs-check write probe" "$script_a"
    vg_ssh_bash "$HOST_B" "fs-check look for probe" "$script_b"
    vg_ssh_bash "$HOST_A" "fs-check clean up" "rm -f $REMOTE_SHARE/.vgen_probe/$token"
    echo "+ (dry run) would record yes/no in $VG_LOCAL_STATE/shared_fs" >&2
    return 0
  fi
  out=$(vg_ssh_bash "$HOST_A" "fs-check write probe" "$script_a") || vg_die "cannot write the probe on $HOST_A"
  printf '%s\n' "$out" | sed 's/^/  A: /'
  out=$(vg_ssh_bash "$HOST_B" "fs-check look for probe" "$script_b") || vg_die "cannot reach $HOST_B"
  printf '%s\n' "$out" | sed 's/^/  B: /'
  VG_TRACE=0 vg_ssh_bash "$HOST_A" "fs-check clean up" "rm -f $REMOTE_SHARE/.vgen_probe/$token" || true
  mkdir -p "$VG_LOCAL_STATE"
  if printf '%s\n' "$out" | grep -q '^SEEN=yes'; then
    echo yes > "$VG_LOCAL_STATE/shared_fs"
    vg_log "RESULT: $REMOTE_SHARE IS shared by A and B. Models are downloaded once (on A); B only verifies."
  else
    echo no > "$VG_LOCAL_STATE/shared_fs"
    vg_warn "RESULT: $REMOTE_SHARE is NOT shared. B downloads its own models; the W2 queues (which hand data"
    vg_warn "over through \$SHARE) cannot run as designed - see deploy/RUNBOOK.md, troubleshooting."
  fi
}

st_download() {
  local sfs m rc=0 st
  sfs=$(shared_fs)
  if [ "$TARGET" = both ] && [ "$sfs" = unknown ] && [ "$FORCE" != 1 ] && [ "$DRY_RUN" != 1 ]; then
    vg_die "unknown whether /root/autodl-fs is shared: run 'deploy/pipeline.sh fs-check' first (or download a / b separately)"
  fi
  for m in $(machines); do
    if [ "$m" = A ]; then
      job_stage A download "bash deploy/download_models.sh --machine A $DL_ARGS_A && bash deploy/fetch_prompts.sh" setup || rc=1
    elif [ "$sfs" = yes ]; then
      if [ "$DRY_RUN" != 1 ]; then
        st=$(VG_TRACE=0 vg_job_state "$HOST_A" download || true)
        case "$st" in
          done*) ;;
          running*) if [ "$WAIT" = 1 ]; then vg_job_wait "$HOST_A" download || { rc=1; continue; }
                    else vg_log "[B] waits for A's download (running); re-run 'download b' later or use --wait"; continue; fi ;;
          *) if [ "$FORCE" != 1 ]; then vg_warn "[B] shared storage: A's download is '$st'; run 'download a' first"; rc=1; continue; fi ;;
        esac
      fi
      job_stage B download "bash deploy/download_models.sh --machine B --verify-only $DL_ARGS_B && bash deploy/fetch_prompts.sh --verify-only" setup || rc=1
    else
      job_stage B download "bash deploy/download_models.sh --machine B $DL_ARGS_B && bash deploy/fetch_prompts.sh" setup || rc=1
    fi
  done
  return "$rc"
}

st_verify() {
  local m rc=0
  for m in $(machines); do job_stage "$m" verify "python deploy/verify_env.py --machine $m $VERIFY_ARGS" download || rc=1; done
  return "$rc"
}

check_queue_files() {
  local m=$1 f bad=""
  for f in "exp/queue_$m.sh" exp/queue_lib.sh; do
    [ -f "$f" ] || bad="$bad $f (W2 file, see docs/RUNNERS.md)"
  done
  f=QUEUE_ENV_$m
  [ -f "${!f}" ] || bad="$bad ${!f} (generated by 'deploy/pipeline.sh push')"
  [ -z "$bad" ] && return 0
  if [ "$DRY_RUN" = 1 ]; then vg_warn "(dry run) missing locally:$bad"; else vg_die "missing locally:$bad"; fi
}

st_smoke() {
  local m rc=0 cmd
  check_frozen 0
  for m in $(machines); do
    check_queue_files "$m"
    cmd=SMOKE_CMD_$m
    # --force must also reach the queue, otherwise its smoke__<M>.done marker makes it skip the re-run
    if [ "$FORCE" = 1 ]; then
      job_stage "$m" smoke "${!cmd} --force" verify || rc=1
    else
      job_stage "$m" smoke "${!cmd}" verify || rc=1
    fi
  done
  return "$rc"
}

st_start_queues() {
  local m rc=0 cmd sfs
  check_frozen 1
  sfs=$(shared_fs)
  if [ "$sfs" != yes ]; then
    if [ "$FORCE" = 1 ] || [ "$DRY_RUN" = 1 ]; then vg_warn "shared storage is '$sfs'; a real run needs 'yes' (fs-check) or --force"
    else vg_die "the W2 queues hand data over through $REMOTE_PROJECT_SHARE, which must be shared by A and B (now: '$sfs'). Run fs-check."; fi
  fi
  for m in $(machines); do
    check_queue_files "$m"
    cmd=QUEUE_CMD_$m
    job_stage "$m" queue "${!cmd}" smoke || rc=1
  done
  return "$rc"
}

st_queue_plan() {
  local m f
  for m in $(machines); do
    f=QUEUE_ENV_$m
    vg_ssh_bash "$(vg_host_of "$m")" "W2 queue plan ($m)" "$(vg_assign ROOT "$REMOTE_ROOT")
cd \"\$ROOT\" && . deploy/env.sh && bash exp/queue_$m.sh --env ${!f} --dry-run"
  done
}

st_relay() {
  local dir=${TARGET} src dst paths=()
  case "$dir" in a2b) src=$HOST_A dst=$HOST_B; [ ${#EXTRA[@]} -gt 0 ] || read -r -a paths <<< "$RELAY_A2B" ;;
                 b2a) src=$HOST_B dst=$HOST_A; [ ${#EXTRA[@]} -gt 0 ] || read -r -a paths <<< "$RELAY_B2A" ;;
                 *) vg_die "relay needs a direction: a2b or b2a" ;; esac
  [ ${#EXTRA[@]} -eq 0 ] || paths=("${EXTRA[@]}")
  [ ${#paths[@]} -gt 0 ] || vg_die "no paths (give them on the command line or set RELAY_A2B / RELAY_B2A)"
  [ "$(shared_fs)" != yes ] || vg_warn "the file storage is shared; a relay is normally not needed"
  vg_run_always bash "$VG_DEPLOY_DIR/relay.sh" ${COMMON[@]+"${COMMON[@]}"} "$src" "$dst" "${paths[@]}"
}

st_status() {
  local m host
  for m in $(machines); do
    host=$(vg_host_of "$m")
    echo "=== machine $m ($host) ==="
    vg_status "$host" "$LINES" || echo "  cannot reach $host (powered off? port changed?)"
  done
  echo "=== this PC ==="
  echo "  shared /root/autodl-fs: $(shared_fs)"
  for m in A B; do
    if [ -f "$PULL_DEST/$m/.pulls.tsv" ]; then
      tail -n 3 "$PULL_DEST/$m/.pulls.tsv" | awk -F'\t' -v m="$m" '{ printf "  pulled %s: %s verified=%s files=%s (%s)\n", m, $1, $4, $5, $6 }'
    else
      echo "  pulled $m: nothing yet"
    fi
  done
}

pull_args() {  # machine -> extra args for pull_results.sh
  local m=$1
  if [ "$m" = B ] && [ "$(shared_fs)" = yes ]; then echo "--path env --path logs --path state"; fi
}

st_pull() {
  local m rc=0 args
  for m in $(machines); do
    read -r -a args <<< "$(pull_args "$m")"
    [ "$LIGHT" = 1 ] && args+=(--light --gzip)
    vg_run_always bash "$VG_DEPLOY_DIR/pull_results.sh" ${COMMON[@]+"${COMMON[@]}"} ${args[@]+"${args[@]}"} "$(vg_host_of "$m")" || rc=1
  done
  return "$rc"
}

st_shutdown_check() {
  local m host out args chk
  echo "== 关机前检查（只读：只连接我们自己的两台机器，不调用任何 AutoDL 接口）=="
  for m in $(machines); do
    host=$(vg_host_of "$m")
    echo "--- 机器 $m（$host）"
    local script
    script="$(vg_assign ROOT "$REMOTE_ROOT" SHARE "$REMOTE_SHARE")
$(cat <<'EOF'
cd "$ROOT" 2>/dev/null || true
n=0
for f in state/*.running; do
  [ -e "$f" ] || continue
  pid=$(sed -n 's/^pid=//p' "$f")
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo "JOB=$(basename "$f" .running)"; n=$((n + 1)); fi
done
command -v tmux >/dev/null 2>&1 && tmux ls 2>/dev/null | sed -n 's/^\(vgen-[^:]*\):.*/TMUX=\1/p'
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  echo "GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | sed 's/^/GPUPROC=/'
else
  echo "GPU=none (no-GPU mode)"
fi
for d in /root/autodl-tmp "$SHARE"; do
  [ -d "$d" ] && df -hP "$d" | awk -v d="$d" 'NR == 2 { print "DISK=" d " used " $3 " of " $2 }'
done
for d in "$SHARE"/hf "$SHARE"/torch "$SHARE"/vgen/results "$SHARE"/vgen/packages "$SHARE"/vgen/data; do
  [ -d "$d" ] && echo "SHAREUSE=$(du -sh "$d" 2>/dev/null | cut -f1) $d"
done
exit 0
EOF
)"
    if [ "$DRY_RUN" = 1 ]; then
      vg_ssh_bash "$host" "shutdown-check ($m)" "$script"
      read -r -a args <<< "$(pull_args "$m")"
      vg_run_always bash "$VG_DEPLOY_DIR/pull_results.sh" --dry-run --check-only ${args[@]+"${args[@]}"} "$host" || true
      continue
    fi
    if ! out=$(VG_TRACE=0 vg_ssh_bash "$host" "shutdown-check ($m)" "$script" 2>/dev/null); then
      echo "  [?] 连不上（可能已经关机）。请到控制台确认它是“已关机”。"
      continue
    fi
    if printf '%s\n' "$out" | grep -q '^JOB=\|^TMUX='; then
      echo "  [ ] 还有任务在跑：$(printf '%s\n' "$out" | sed -n 's/^\(JOB\|TMUX\)=//p' | sort -u | tr '\n' ' ')"
    else
      echo "  [x] 没有正在运行的 vgen 任务"
    fi
    if printf '%s\n' "$out" | grep -q '^GPUPROC='; then
      echo "  [ ] GPU 上还有进程：$(printf '%s\n' "$out" | sed -n 's/^GPUPROC=//p' | tr '\n' ';')"
    else
      echo "  [x] GPU 上没有进程（$(printf '%s\n' "$out" | sed -n 's/^GPU=//p')）"
    fi
    read -r -a args <<< "$(pull_args "$m")"
    chk=$(VG_TRACE=0 bash "$VG_DEPLOY_DIR/pull_results.sh" --check-only ${args[@]+"${args[@]}"} "$host" 2>/dev/null | tail -n 1) || true
    case "$chk" in
      UNCHANGED*) echo "  [x] 结果已全部拉回并核对（${chk#UNCHANGED }）" ;;
      *) echo "  [ ] 结果还没有全部拉回：${chk:-无法判断}；运行 deploy/pipeline.sh pull $(echo "$m" | tr AB ab)" ;;
    esac
    printf '%s\n' "$out" | sed -n 's/^DISK=/  [i] 磁盘 /p'
    printf '%s\n' "$out" | sed -n 's/^SHAREUSE=/  [i] 文件存储占用 /p'
  done
  cat <<'EOF'
--- 控制台里要你自己确认的事（这里查不到，也不会去查）
  [ ] A、B 两台实例都已"关机"（按量计费：关机后不再收 GPU 费用）
  [ ] 包日 / 包周没用完的，已在控制台转回按量计费，退回未用部分
  [ ] 扩过容的数据盘已缩容（扩容部分按天收费）
  [ ] 文件存储 20 GB 以内免费，超出部分 ¥0.01/GB/天；本机有完整副本、哈希核对过之后，删不删由你决定
  [ ] 记住：实例连续关机 15 天会被释放，数据盘上的内容一起删除
  [ ] 学术加速已关（我们的脚本下载完会自己关；手动开过的执行 unset http_proxy && unset https_proxy）
  [ ] 在 deploy/AUTODL_CHECKLIST.md 的费用表里记下本次开销和余额
EOF
}

case "$STAGE" in
  push) st_push ;;
  setup) st_setup ;;
  fs-check) st_fs_check ;;
  download) st_download ;;
  verify) st_verify ;;
  smoke) st_smoke ;;
  start-queues) st_start_queues ;;
  status) st_status ;;
  pull) st_pull ;;
  shutdown-check) st_shutdown_check ;;
  queue-env) st_queue_env ;;
  queue-plan) st_queue_plan ;;
  relay) st_relay ;;
  *) usage; exit 2 ;;
esac

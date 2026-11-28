#!/usr/bin/env bash
# Run and watch long jobs on vgen-a / vgen-b so that they survive SSH disconnects
# (tmux session vgen-<job>; setsid+nohup when tmux is missing). Run from Windows Git Bash.
#
#   bash deploy/remote.sh run    [--dry-run] [--shutdown-after] <host> <job> <command ...>
#   bash deploy/remote.sh sh     [--dry-run] <host> <command ...>     short command now, output here
#   bash deploy/remote.sh status [--dry-run] [-n LINES] <host> [job]
#   bash deploy/remote.sh tail   [--dry-run] [-n LINES] [-f] <host> <job>
#   bash deploy/remote.sh attach [--dry-run] <host> <job>             tmux attach (detach: Ctrl-b d)
#   bash deploy/remote.sh stop   [--dry-run] <host> <job>
#   bash deploy/remote.sh wait   [--dry-run] <host> <job>
#
# Jobs run in $REMOTE_ROOT (default /root/vgen) with deploy/env.sh loaded; the command words are joined
# like ssh does. Log: $REMOTE_ROOT/logs/<job>-<stamp>.log (+ <job>.latest.log); state: $REMOTE_ROOT/state/.
# --shutdown-after: power the instance off when the job ends with exit code 0 (AutoDL 'shutdown'; unverified).
set -euo pipefail
# shellcheck disable=SC1091
. "$(dirname "${BASH_SOURCE[0]}")/lib_local.sh"

usage() { sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; }
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) break ;;
  esac
done
SUB=${1:-}
[ -n "$SUB" ] || { usage; exit 2; }
shift
SHUT=0 LINES=20 FOLLOW=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --shutdown-after) SHUT=1 ;;
    -n) LINES=$2; shift ;;
    -f|--follow) FOLLOW=1 ;;
    --) shift; break ;;
    -*) vg_die "unknown option: $1" ;;
    *) break ;;
  esac
  shift
done
HOST=${1:-}
[ -n "$HOST" ] || vg_die "no host given"
shift
MACHINE=$(vg_machine_of "$HOST")

case "$SUB" in
  run)
    JOB=${1:-}; [ -n "$JOB" ] || vg_die "no job name"; shift
    [ $# -gt 0 ] || vg_die "no command"
    vg_job_start "$HOST" "$MACHINE" "$JOB" "$*" "$SHUT"
    ;;
  sh)
    [ $# -gt 0 ] || vg_die "no command"
    SCRIPT="$(vg_assign ROOT "$REMOTE_ROOT" CMD "$*")
cd \"\$ROOT\" 2>/dev/null || { echo \"\$ROOT missing on \$(hostname)\" >&2; exit 4; }
[ -f deploy/env.sh ] && . deploy/env.sh
bash -c \"\$CMD\""
    vg_ssh_bash "$HOST" "sh: $*" "$SCRIPT"
    ;;
  status)
    vg_status "$HOST" "$LINES" "${1:-}"
    ;;
  tail)
    JOB=${1:-}; vg_check_name "$JOB"
    F="$REMOTE_ROOT/logs/$JOB.latest.log"
    if [ "$FOLLOW" = 1 ]; then
      vg_run ssh "${VG_SSH_OPTS[@]}" "$HOST" "tail -n $LINES -F $F"
    else
      vg_run ssh "${VG_SSH_OPTS[@]}" "$HOST" "tail -c 200000 $F | tr '\r' '\n' | grep -v '^[[:space:]]*\$' | tail -n $LINES"
    fi
    ;;
  attach)
    JOB=${1:-}; vg_check_name "$JOB"
    vg_run ssh -t -o ConnectTimeout="$SSH_CONNECT_TIMEOUT" "$HOST" "tmux attach -t =vgen-$JOB"
    ;;
  stop)
    JOB=${1:-}; vg_check_name "$JOB"
    SCRIPT="$(vg_assign ROOT "$REMOTE_ROOT" JOB "$JOB")
$(cat <<'EOF'
cd "$ROOT" || exit 4
if command -v tmux >/dev/null 2>&1 && tmux has-session -t "=vgen-$JOB" 2>/dev/null; then
  tmux kill-session -t "=vgen-$JOB" && echo "stopped tmux session vgen-$JOB"
elif [ -f "state/$JOB.running" ]; then
  pid=$(sed -n 's/^pid=//p' "state/$JOB.running")
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"
    echo "sent TERM to job $JOB (pid $pid)"
  else
    echo "job $JOB is not running"
  fi
else
  echo "job $JOB is not running"
fi
EOF
)"
    vg_ssh_bash "$HOST" "stop job $JOB" "$SCRIPT"
    ;;
  wait)
    JOB=${1:-}; vg_check_name "$JOB"
    vg_job_wait "$HOST" "$JOB"
    ;;
  *) usage; exit 2 ;;
esac

#!/usr/bin/env bash
# Local CPU rehearsal of every W2 runner (docs/RUNNERS.md section 8). Never touches a GPU.
# Machines A and B are simulated as two output sub-trees of one results root on the local disk (results/dryrun).
# Local SD1.5 at 128 px, T=4 (gate dry run: T=3, its own two built-in prompts); SDXL = tiny stand-in; LCM-LoRA,
# swap and distilled models = labelled stand-ins. Numbers are meaningless; only the pipeline is checked.
#
#   bash exp/rehearse_cpu.sh [results/dryrun] [LIMIT=3]
set -u
OUT="${1:-results/dryrun}"
LIMIT="${2:-3}"
PY=".venv/Scripts/python.exe"
[ -x "$PY" ] || PY=python
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
CLIP="${VGEN_CLIP_PATH:-F:/ai-cache/huggingface/hub/models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41}"
cd "$(dirname "$0")/.." || exit 2
mkdir -p "$OUT"
TIMES="$OUT/REHEARSAL_TIMES.tsv"
[ -f "$TIMES" ] || printf 'step\texit\tseconds\tcommand\n' > "$TIMES"
FAILS=0

step() {  # name command...
  local name="$1"; shift
  local t0=$SECONDS
  echo "=== $(date '+%F %T') $name: $*"
  "$@" > "$OUT/logs_rehearsal_$name.txt" 2>&1
  local rc=$?
  printf '%s\t%s\t%s\t%s\n' "$name" "$rc" "$((SECONDS - t0))" "$*" >> "$TIMES"
  echo "    exit $rc in $((SECONDS - t0)) s (log $OUT/logs_rehearsal_$name.txt)"
  [ "$rc" = 0 ] || { FAILS=$((FAILS + 1)); tail -20 "$OUT/logs_rehearsal_$name.txt"; }
}

# CPU affinity: 4 logical CPUs for the gate dry run too (its own code asks for 8 torch threads)
AFF=("$PY" -c "import os, psutil, subprocess, sys; p = subprocess.Popen([os.path.abspath(sys.argv[1])] + sys.argv[2:]); psutil.Process(p.pid).cpu_affinity(list(range(4))); sys.exit(p.wait())")

step gate_dryrun "${AFF[@]}" "$PY" exp/gate_run.py dryrun --out "$OUT/gate"
step dry_tsv "$PY" exp/common.py dry-tsv --out "$OUT/PartiPrompts_dryrun.tsv"
step prompts "$PY" exp/common.py prompts --tsv "$OUT/PartiPrompts_dryrun.tsv" --root "$OUT" --gate-prompts "$OUT/gate/prompts.json"
for M in A B; do step "smoke_$M" "$PY" exp/smoke_run.py --machine "$M" --root "$OUT" --dry; done
for M in A B; do step "e3_calib_produce_$M" "$PY" exp/cert_run.py calib-produce --machine "$M" --root "$OUT" --limit "$LIMIT" --dry; done
step e3_test_produce_refused "$PY" exp/cert_run.py test-produce --machine A --root "$OUT" --limit "$LIMIT" --dry
for M in A B; do step "e3_calib_verify_$M" "$PY" exp/cert_run.py calib-verify --machine "$M" --root "$OUT" --limit "$LIMIT" --dry; done
step e3_freeze "$PY" exp/cert_run.py freeze-tau --machine A --root "$OUT" --limit "$LIMIT" --dry
step e3_freeze_again "$PY" exp/cert_run.py freeze-tau --machine A --root "$OUT" --limit "$LIMIT" --dry
for M in A B; do step "e3_test_produce_$M" "$PY" exp/cert_run.py test-produce --machine "$M" --root "$OUT" --limit "$LIMIT" --dry; done
for M in A B; do step "e3_test_verify_$M" "$PY" exp/cert_run.py test-verify --machine "$M" --root "$OUT" --limit "$LIMIT" --dry; done
step e3_report "$PY" exp/cert_run.py report --root "$OUT" --limit "$LIMIT" --dry
for M in A B; do step "e2_produce_$M" "$PY" exp/matrix_run.py produce --machine "$M" --root "$OUT" --limit 2 --dry; done
step e2b_regen_A "$PY" exp/matrix_run.py e2b-regen --machine A --root "$OUT" --limit 2 --dry
for M in A B; do step "e2_verify_$M" "$PY" exp/matrix_run.py verify --machine "$M" --root "$OUT" --limit 2 --dry; done
for M in A B; do step "e2b_verify_$M" "$PY" exp/matrix_run.py e2b-verify --machine "$M" --root "$OUT" --limit 2 --dry; done
step e2_summary "$PY" exp/matrix_run.py summary --root "$OUT" --limit 2 --dry
step e4_produce_A "$PY" exp/steer_run.py produce --machine A --root "$OUT" --limit "$LIMIT" --self-check 1 --dry
step e4_verify_B "$PY" exp/steer_run.py verify --machine B --root "$OUT" --limit "$LIMIT" --dry
step e4_score "$PY" exp/steer_run.py score --root "$OUT" --limit "$LIMIT" --clip-path "$CLIP" --dry
step e4_summary "$PY" exp/steer_run.py summary --root "$OUT" --limit "$LIMIT" --dry
echo "rehearsal finished with $FAILS failing step(s) (e3_test_produce_refused is expected to exit 3)"

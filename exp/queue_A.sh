#!/usr/bin/env bash
# Machine A (RTX 4090) queue: prompts -> E0 smoke -> gate sd15 -> gate sdxl -> E3 -> E2 (+E2b) -> E4
# -> gate analysis + summaries -> package. Resumable (stage markers + per-unit outputs); see docs/RUNNERS.md.
# (gate_analyze is CPU-only and runs late so that A never idles on B; run it by hand any time:
#  python exp/gate_run.py analyze --out $RESULTS/gate)
#
#   bash exp/queue_A.sh --env exp/queue.env --dry-run     # print the plan
#   bash exp/queue_A.sh --env exp/queue.env [--shutdown]  # run (e.g. inside tmux)
#
# Hand-off with machine B (markers in $RESULTS/queue/markers):
#   B waits for A's gate reference (ref:sd15, ref:sdxl), e3_calib_produce__A, e3_freeze__A, e3_test_produce__A,
#   e2_produce__A, e2b_regen__A, e4_produce__A.  A waits for B's markers named in the second column below.
. "$(dirname "${BASH_SOURCE[0]}")/queue_lib.sh"
q_init A "$@"
R="$RESULTS"
G="$RESULTS/gate"

# stage             waits for                          command
q_stage gate_prompts     -                                 -- "${PY[@]}" exp/gate_run.py prompts --tsv "$PARTI_TSV" --out "$G"
q_stage prompts          gate_prompts__A                   -- "${PY[@]}" exp/common.py prompts --tsv "$PARTI_TSV" --root "$R" --gate-prompts "$G/prompts.json"
q_stage smoke            -                                 -- "${PY[@]}" exp/smoke_run.py --machine A --root "$R"
q_stage gate_sd15        gate_prompts__A                   -- "${PY[@]}" exp/gate_run.py run --model sd15 --machine A --out "$G"
q_stage gate_sdxl        gate_prompts__A                   -- "${PY[@]}" exp/gate_run.py run --model sdxl --machine A --out "$G"
q_stage e3_calib_produce prompts__A                        -- "${PY[@]}" exp/cert_run.py calib-produce --machine A --root "$R"
q_stage e3_calib_verify  e3_calib_produce__B               -- "${PY[@]}" exp/cert_run.py calib-verify --machine A --root "$R"
q_stage e3_freeze        e3_calib_verify__A,e3_calib_verify__B -- "${PY[@]}" exp/cert_run.py freeze-tau --machine A --root "$R"
q_stage e3_test_produce  e3_freeze__A                      -- "${PY[@]}" exp/cert_run.py test-produce --machine A --root "$R"
q_stage e3_test_verify   e3_test_produce__B                -- "${PY[@]}" exp/cert_run.py test-verify --machine A --root "$R"
q_stage e2_produce       prompts__A                        -- "${PY[@]}" exp/matrix_run.py produce --machine A --root "$R"
q_stage e2b_regen        gate_sd15__A                      -- "${PY[@]}" exp/matrix_run.py e2b-regen --machine A --root "$R"
q_stage e2_verify        e2_produce__A,e2_produce__B       -- "${PY[@]}" exp/matrix_run.py verify --machine A --root "$R"
q_stage e2b_verify       e2b_regen__A                      -- "${PY[@]}" exp/matrix_run.py e2b-verify --machine A --root "$R"
q_stage e4_produce       e3_freeze__A                      -- "${PY[@]}" exp/steer_run.py produce --machine A --root "$R"
q_stage e4_score         e4_produce__A                     -- "${PY[@]}" exp/steer_run.py score --machine A --root "$R" --clip-path "$VGEN_CLIP_PATH"
q_stage gate_analyze     gate_sd15__A,gate_sd15__B,gate_sdxl__A,gate_sdxl__B -- "${PY[@]}" exp/gate_run.py analyze --out "$G"
q_stage e3_report        e3_test_verify__A,e3_test_verify__B -- "${PY[@]}" exp/cert_run.py report --root "$R"
q_stage e2_summary       e2_verify__A,e2_verify__B,e2b_verify__A,e2b_verify__B -- "${PY[@]}" exp/matrix_run.py summary --root "$R"
q_stage e4_summary       e4_score__A,e4_verify__B          -- "${PY[@]}" exp/steer_run.py summary --root "$R"
q_stage package          queue_end__B                      -- q_package
q_finish

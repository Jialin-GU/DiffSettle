#!/usr/bin/env bash
# Machine B (A800 / A100-class) queue: E0 smoke -> gate sd15 (B9, B10) -> gate sdxl -> E3 -> E2 (+E2b) -> E4 verify
# -> package. Resumable (stage markers + per-unit outputs); see docs/RUNNERS.md.
#
#   bash exp/queue_B.sh --env exp/queue.env --dry-run     # print the plan
#   bash exp/queue_B.sh --env exp/queue.env [--shutdown]  # run (e.g. inside tmux)
#
# B polls the shared markers of machine A (timeout WAIT_TIMEOUT_H). e2_produce has no dependency on A, so it runs
# right after e3_calib_produce instead of after E3: B would otherwise idle for hours while A runs the SDXL gate.
. "$(dirname "${BASH_SOURCE[0]}")/queue_lib.sh"
q_init B "$@"
R="$RESULTS"
G="$RESULTS/gate"

# stage             waits for                  command
q_stage smoke            -                         -- "${PY[@]}" exp/smoke_run.py --machine B --root "$R"
q_stage prompts          -                         -- "${PY[@]}" exp/common.py prompts --tsv "$PARTI_TSV" --root "$R" --gate-prompts "$G/prompts.json"
q_stage gate_sd15        ref:sd15                  -- "${PY[@]}" exp/gate_run.py run --model sd15 --machine B --out "$G"
q_stage gate_sdxl        ref:sdxl                  -- "${PY[@]}" exp/gate_run.py run --model sdxl --machine B --out "$G"
q_stage e3_calib_produce prompts__B                -- "${PY[@]}" exp/cert_run.py calib-produce --machine B --root "$R"
q_stage e2_produce       prompts__B                -- "${PY[@]}" exp/matrix_run.py produce --machine B --root "$R"
q_stage e3_calib_verify  e3_calib_produce__A       -- "${PY[@]}" exp/cert_run.py calib-verify --machine B --root "$R"
q_stage e3_test_produce  e3_freeze__A              -- "${PY[@]}" exp/cert_run.py test-produce --machine B --root "$R"
q_stage e3_test_verify   e3_test_produce__A        -- "${PY[@]}" exp/cert_run.py test-verify --machine B --root "$R"
q_stage e2_verify        e2_produce__A,e2_produce__B -- "${PY[@]}" exp/matrix_run.py verify --machine B --root "$R"
q_stage e2b_verify       e2b_regen__A              -- "${PY[@]}" exp/matrix_run.py e2b-verify --machine B --root "$R"
q_stage e4_verify        e4_produce__A             -- "${PY[@]}" exp/steer_run.py verify --machine B --root "$R"
q_stage package          -                         -- q_package
q_finish

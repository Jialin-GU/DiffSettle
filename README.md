# DiffSettle: code, pre-registrations and results

Artifact for the paper *DiffSettle: A Blockchain Framework for Auditing and Settling Outsourced
Diffusion Generation* (BlockSys 2027, Track 3). It holds the protocol library, the GPU experiment
runners, the Solidity contract and its tests, the analysis that produces every number, table and
data figure in the paper, the two frozen pre-registrations with their deviation logs, and the
archived results of all experiments (JSON; latents and images are listed under
[Not included](#not-included)).

## Contents

| Path | What it is |
|---|---|
| `vgen/` | Protocol library: commitment spec, Merkle tree, seed-derived noise, step sampling (`spec.py`); sampler and single-step check (`engine.py`); model loading (`models.py`); trajectory commitments and evidence (`trace.py`); EIP-4844 blob encoding (`blob.py`) |
| `exp/` | GPU runners: E1 gate `gate_run.py`, E0 timing `smoke_run.py`, E3 certification `cert_run.py`, E2 precision matrix `matrix_run.py`, E4 steering `steer_run.py`; two-machine job queue `queue_A.sh`, `queue_B.sh`, `queue_lib.sh` |
| `contracts/` | `src/DiffSettle.sol` (with `SpotCheck.sol`, the v1 baseline); Foundry unit and invariant tests; `script/mutation_check.py` |
| `analysis/` | Statistics, certification, precision matrix, steering, bond-feasibility interval, committee simulation; `run_all.py` regenerates the paper's tables, numbers and figures; data layout in `SCHEMAS.md` |
| `tools/` | E5 on-chain cost `chain_bench.py`, E8 end-to-end demo `e2e_demo.py`, golden vectors for the Solidity tests `make_golden.py` |
| `deploy/` | Cloud setup: pinned requirements, model download with pinned revisions (`models_plan.json`, `download_models.py`), prompt fetch, environment check, pipeline driver |
| `tests/` | Python tests and the synthetic analysis fixtures |
| `GATE.md`, `GATE.sha256` | Pre-registration of E1, frozen 2026-10-22 19:38:16 +0800 |
| `docs/PREREG_ADDENDUM.md`, `.sha256` | Pre-registration of E2, E3, E4 and E7, frozen 2026-11-22 01:28:49 +0800 |
| `GATE_DEVIATIONS.md`, `docs/PREREG_DEVIATIONS.md`, `docs/GATE_RUNNER_CHANGES.md` | Everything done differently from the frozen files, and every change to the gate runner |
| `GATE_RESULTS.md` | E1 gate verdict as computed by `exp/gate_run.py analyze` |
| `docs/RUNNERS.md`, `docs/CHAIN_DESIGN.md` | Runner commands and output formats; contract design, state machine, threat-to-test map, cost |
| `results/gpu/` | Archived GPU results of E0--E4 (`smoke/`, `gate/`, `e2/`, `e3/`, `e4/`, `prompts/`), per-job JSON, manifests and logs; `queue/` holds the job-queue logs and the code digests both machines recorded |
| `results/gpu_env/`, `results/gpu_pipeline_logs/` | `nvidia-smi`, `pip freeze`, package versions, model and prompt manifests of the GPU machines; setup, download, smoke and queue logs |
| `results/chain/`, `results/e2e/` | E5 cost measurements, invariant-test action counts and mutation check; E8 demo record (`E2E.md`, `e2e_results.json`, four demo images) |
| `paper/generated/`, `paper/figs/generated/` | Numbers, tables and figures as typeset in the paper, as written by `analysis/run_all.py` and `analysis/extra_numbers.py` |
| `RELEASE_MANIFEST.txt` | Size and SHA-256 of every file in this repository |

The design notes and the pre-registration files are in Chinese. The pre-registrations and deviation
logs are kept byte for byte, because the paper cites their SHA-256.

## Quick checks (CPU only)

Requirements: Python 3.12 and `pip install -r requirements.txt` (CPU wheels are enough); for the
contract tests, [Foundry](https://book.getfoundry.sh/) 1.8.5. No GPU and no model weights are needed
for anything in this section.

**1. Pre-registration hashes.**

```bash
sha256sum GATE.md docs/PREREG_ADDENDUM.md
```

They match `GATE.sha256` (`3ff38064...`) and `docs/PREREG_ADDENDUM.sha256` (`c5b86a75...`), the
prefixes printed in Sect. 6 of the paper.

**2. Code identity.** Before every job, both GPU machines recorded a digest of `vgen/*.py`,
`exp/*.py` and `exp/*.sh`:

```bash
python exp/common.py code-digest
cat results/gpu/queue/markers/code__A.digest results/gpu/queue/markers/code__B.digest
```

All three print `2403c597e20144b1f788d50aeb5a0cb17931770f7dda5c1f02d9165a7aa1de97`, so the code here
is the code that produced the GPU results.

**3. Numbers, tables and figures from the archived results.**

```bash
python analysis/run_all.py --results results/gpu --plot-python "$(python -c 'import sys; print(sys.executable)')"
python analysis/extra_numbers.py
git status --short paper/
```

This takes well under a minute. It recomputes E1--E4 and E7 from `results/gpu/` and reads E5 and E8
from `results/chain/` and `results/e2e/`. All 24 `.tex` files in `paper/generated/` and
`GATE_RESULTS.md` come out byte-identical. The figure PDFs differ only in their embedded creation
dates, and `paper/generated/data/analysis_results.json` only in its metadata (generation time, code
digest, file paths) and in the list of E4 example images. Those images are not included, so
`fig_steer_examples.pdf`, which the paper does not use, is skipped and keeps its archived version.

**4. Tests.**

```bash
CUDA_VISIBLE_DEVICES= python -m pytest
cd contracts && forge test
```

On this repository the Python suite gives 139 passed and 2 skipped: one test needs the CPU pilot
data, which is not included, and one needs the optional `ckzg` package. `forge test` passes all 51
tests, including invariant fuzzing with 64 runs of depth 400 (25,600 calls). It appends the action counts of the invariant run to
`results/chain/invariant_action_counts.csv`, so run `git checkout -- results/chain` afterwards to
restore the archived file.

## Where each experiment lives

| Exp. | Paper | Code | Archived results |
|---|---|---|---|
| E0 | per-step timing | `exp/smoke_run.py` | `results/gpu/smoke/` |
| E1 | gate: separation and re-run drift, SD1.5 and SDXL (Fig. 3) | `exp/gate_run.py`, `analysis/gate_bridge.py` | `results/gpu/gate/`, `GATE_RESULTS.md` |
| E2 | 6x6 precision matrix; E2b cheat re-checks (Fig. 4a) | `exp/matrix_run.py`, `analysis/matrix_analysis.py` | `results/gpu/e2/` |
| E3 | false-slash certification of the fp16 tier (Fig. 3, Sect. 5.1) | `exp/cert_run.py`, `analysis/cert_analysis.py` | `results/gpu/e3/` (`tau/` holds the frozen tolerance table) |
| E4 | steering within the tolerance | `exp/steer_run.py`, `analysis/steer_analysis.py` | `results/gpu/e4/` |
| E5 | on-chain cost (Table 2) | `tools/chain_bench.py` | `results/chain/costs.json`, `costs.md` |
| E6 | contract unit and invariant tests | `contracts/test/` | `results/chain/invariant_action_counts.*`, `mutation_check.md` |
| E7 | bond-feasibility interval, committee rules (Fig. 4b) | `analysis/bond_region.py`, `analysis/committee_sim.py` | computed from E1--E3 |
| E8 | end-to-end demo on a local chain | `tools/e2e_demo.py` | `results/e2e/` |

E1 follows `GATE.md`, and E2--E4 and E7 follow `docs/PREREG_ADDENDUM.md`. E5, E6 and E8 ran on a
CPU before the addendum was frozen and are not pre-registered.

## Re-running the GPU experiments

The runs used two cloud machines with torch 2.6.0+cu124, diffusers 0.36.0 and transformers 4.57.1:
GPU A, an RTX 4090 24 GB (driver 580.105.08), and GPU B, an A800-SXM4-80GB (driver 580.126.09),
for about 26 GPU-hours in all.

1. On each machine: `deploy/setup_env.sh` (packages pinned in `deploy/requirements-cloud.txt`; the
   exact environment is in `results/gpu_env/pip_freeze.txt`), then `deploy/download_models.sh` (model
   revisions pinned in `deploy/models_plan.json`, about 32.5 GB), then `deploy/fetch_prompts.sh`
   (PartiPrompts).
2. `deploy/verify_env.py` records the GPU, driver and package versions, checks the pins and the
   model files, and times one UNet step.
3. Start `exp/queue_A.sh` on GPU A and `exp/queue_B.sh` on GPU B. Their shared directory is set in
   `deploy/queue_A.env` / `queue_B.env`. A stage is blocked if the two machines' code digests
   differ. `docs/RUNNERS.md` lists every command, directory and output format.

`deploy/pipeline.sh` drives these steps from a workstation over SSH (`deploy/ssh_config.template`).
`exp/rehearse_cpu.sh` rehearses every runner on a CPU at 128 px with a local SD1.5 snapshot; its
numbers are meaningless and only test the pipeline. The local paths in `vgen/models.py` and
`exp/rehearse_cpu.sh` belong to the authors' workstation and are used only for such CPU runs; on the
cloud machines models are resolved through `HF_HOME` (`deploy/env.sh`).

## Not included

- **Model weights.** They are downloaded from Hugging Face at the revisions pinned in
  `deploy/models_plan.json`.
- **Latent trajectories and images.** The 1,350 committed latent trajectories (3.7 GB) and the
  1,350 decoded images (742 MB) are in the full results archive on Zenodo,
  <https://doi.org/10.5281/zenodo.24627586> (4,504,094,720 bytes, SHA-256
  `c838ac26b271d06ec86b7f530c039e6dbce941ae4e3890419c5f88dff4086ece`). Its text files are
  byte-identical to their copies in `results/gpu/`, which in addition has four queue logs and
  markers written after the archive was packed. No number in the paper needs the arrays: step 3
  above recomputes everything from the JSON records.

## Licenses

Code: MIT (see `LICENSE`). The prompt list in `results/gpu/prompts/` is derived from PartiPrompts (Apache-2.0, <https://github.com/google-research/parti>). The demo images in
`results/e2e/` were generated with Stable Diffusion v1.5 (CreativeML OpenRAIL-M).

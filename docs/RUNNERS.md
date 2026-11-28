# GPU 实验执行器与任务队列（W2）：操作说明与输出格式

- 版本 v1，2026-11-21。范围：E0 冒烟测速、E1 关卡（调用 `exp/gate_run.py`）、E2/E2b 精度矩阵、E3 主档认证、E4 容差内偏离。
- 实验口径以 `GATE.md` 和 `docs/PREREG_ADDENDUM.md` 为准，本文只讲怎么跑、产物在哪里、文件长什么样。
- 标注：**[推算]** 是按假设算的数，**[实测]** 是本机实际跑出来的数（只有 CPU 演练）。
- W3 的上云工具包（`deploy/`）从它的操作手册里调用本文的队列脚本；接口见第 2 节和第 6 节。

## 1. 文件一览

| 文件 | 作用 |
|---|---|
| `exp/common.py` | 公共工具：按排名取提示词、种子、6 种计算配置和 R\*、轨迹存取（带 SHA-256 清单）、断点续跑的单元文件、环境记录、结构化日志；另有几个命令行小工具 |
| `exp/smoke_run.py` | E0：每台机器把要用到的所有设置各跑 2 个提示词，测秒/步、峰值显存、OOM/NaN，推算整个队列的时长 |
| `exp/cert_run.py` | E3：标定集生成与互验、冻结容差表、测试集生成与互验、汇总 |
| `exp/matrix_run.py` | E2：6×6 精度矩阵；E2b：重生成关卡的 4 种作弊轨迹并复算 |
| `exp/steer_run.py` | E4：贪心引导、随机方向对照、B 机复算、PSNR/LPIPS/CLIP 打分 |
| `exp/queue_A.sh`、`exp/queue_B.sh` | 两台机器的任务队列（bash） |
| `exp/queue_lib.sh` | 队列的公共函数：阶段标记、等待、重试、日志、打包、关机 |
| `exp/queue.env.example` | 队列配置模板：共享目录、模型路径、机器标签、关机开关等 |
| `exp/rehearse_cpu.sh` | 本机 CPU 演练：把所有执行器在 CPU 上走一遍 |
| `tests/test_runners.py` | 执行器的单元测试（小模型，几十秒） |
| `docs/GATE_RUNNER_CHANGES.md` | 对 `exp/gate_run.py` 的改动及原因；其中第 3 条要你决定 |

## 2. 开跑：两台机器各三步

**前提**（W3 负责）：
- 两台机器都挂载了同一个共享目录。
- 项目代码已拷到 `REPO`。
- 环境按 `docs/CLOUD_SETUP.md` 装好（torch 2.6.0 CUDA 版、diffusers 0.36.0、transformers 4.57.1、accelerate、peft）。
- 全部固定版本的模型已下载到 `HF_HOME`。
- `PartiPrompts.tsv` 和 CLIP ViT-L/14 目录已放到配置里写的位置。

1. 复制配置并修改：

```bash
cp exp/queue.env.example exp/queue.env
```

   - 在 A 机上 `MACHINE=A`，B 机上 `MACHINE=B`。
   - 核对 `SHARE`、`REPO`、`PYTHON`、`HF_HOME`、`PARTI_TSV`、`VGEN_CLIP_PATH`。
   - `VGEN_GATE_VAE_DEVICE=cuda`，两台必须一致。依据是 PREREG_ADDENDUM 第 0 节和 `GATE_DEVIATIONS.md` D2：所有解码都在产出该潜变量的 GPU 上做，fp32、关 TF32。见 `GATE_RUNNER_CHANGES.md` 第 3 条。

2. 先看计划。这一步什么都不执行、不写任何文件：

```bash
bash exp/queue_A.sh --env exp/queue.env --dry-run
```

3. 正式运行。建议放在 tmux 里，断开 SSH 也不停：

```bash
tmux new -s vgen "bash exp/queue_A.sh --env exp/queue.env --shutdown"
```

B 机同样执行，把脚本换成 `exp/queue_B.sh`。两台机器可以同时启动，B 会自己等 A 的产物。

**队列的命令行参数**

| 参数 | 含义 |
|---|---|
| `--env FILE` | 配置文件，默认 `exp/queue.env` |
| `--dry-run` | 只打印计划：阶段、依赖、完整命令、每个阶段的标记状态 |
| `--shutdown` | 队列结束后调用 `/usr/bin/shutdown`，等同于 `SHUTDOWN=1`。只在所有阶段都成功时关机：没有 `.failed`，也没有 `.blocked`；A 机还要求 `package` 阶段已完成。否则机器保持开机，留给你检查（仍在计费），日志里写明原因。Ctrl-C 中断时不关机 |
| `--force` | 只能和 `--only` 一起用：先删掉这些阶段的 `.done` 标记，再重跑。执行器内部仍按单元续跑。例如 `--only smoke --force` 会重测冒烟；W3 的 `pipeline.sh smoke --force` 要把它传进来（见第 12 节） |
| `--only a,b` | 只跑这几个阶段。这是部分运行，不写 `queue_end__<M>` 标记，所以 W3 先跑 `--only smoke` 时，A 不会误以为 B 已经跑完；完整运行开始时会先删掉本机旧的 `queue_end` 标记 |
| `--skip a,b` | 除这几个阶段外都跑 |
| `--stub` | 编排演练：标记、等待、日志、打包都是真的，但不运行任何执行器。本机用它验证 A/B 交接逻辑 |

**退出码**：0 表示全部阶段成功；1 表示有阶段失败或被阻塞，详见队列日志；2 表示参数或配置错误。

**配置项**（`exp/queue.env.example` 里都有注释）

| 变量 | 默认 | 含义 |
|---|---|---|
| `MACHINE` | — | `A` 或 `B`，必须和脚本一致 |
| `SHARE` | — | 共享目录，如 `/root/autodl-fs/vgen` |
| `RESULTS` | `$SHARE/results` | 结果根目录，布局与项目的 `results/` 相同 |
| `REPO` | 脚本所在项目 | 本机的项目目录 |
| `PYTHON` | `python` | 解释器，可带参数，路径里不能有空格 |
| `PARTI_TSV` | `$SHARE/data/PartiPrompts.tsv` | 提示词文件 |
| `HF_HOME`、`HF_HUB_OFFLINE` | `/root/autodl-fs/hf`、`1` | 模型缓存；运行时不联网下载。与 W3 约定的布局一致：`REPO=/root/vgen`、`SHARE=/root/autodl-fs/vgen`、`HF_HOME=/root/autodl-fs/hf`，W3 的 `deploy/pipeline.sh queue-env` 会据此生成 `deploy/queue_<M>.env` |
| `VGEN_CLIP_PATH` | `$SHARE/models/clip-vit-large-patch14` | E4 用的 CLIP ViT-L/14：指向固定版本快照的链接。链接不在时，退回 `$HF_HOME/hub/models--openai--clip-vit-large-patch14/snapshots/32bd6428…`。正式运行中两处都没有，或版本不是 `32bd6428…`，`score` 拒绝运行（退出码 3），不写任何文件 |
| `VGEN_GATE_VAE_DEVICE` | `cuda` | 关卡解码设备（PREREG 第 0 节、GATE_DEVIATIONS D2）。只有 E0 显示 cuda 解码爆显存时，才两台一起改回 `cpu`，并记入偏离记录 |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | 显存分配器设置：减少碎片造成的 OOM，不影响数值 |
| `VGEN_GPU_A_PATTERN`、`VGEN_GPU_B_PATTERN` | `4090`、`A800\|A100\|…` | 显卡名称不匹配机器标签时，执行器拒绝运行（退出码 4），防止标错机器 |
| `WAIT_TIMEOUT_H`、`POLL_S` | 48、60 | 等另一台机器时的超时（小时）和轮询间隔（秒）。超时必须大于 A 机走到该标记所需的时间，并留出余量：B 最长的一次等待，是从它做完关卡到 A 做完整个 SDXL 关卡。开跑后对照 `SMOKE_A.md` 的推算总时长核对一遍 |
| `RETRIES` | 2 | 每个阶段最多跑几次；每次都从中断处续跑 |
| `SHUTDOWN` | 0 | 1 表示结束后关机 |
| `PACKAGE_FULL` | 1 | 1 表示打包时也带上轨迹（.npy）；建议 A=1、B=0 |

## 3. 共享目录布局

```
$SHARE/
  data/PartiPrompts.tsv                    (W3 放置)
  packages/<A|B>/                          打包结果（第 10 节）
  results/                                 = $RESULTS
    prompts/prompts_ranked.json            全部去重排序后的提示词（排名 = 下标 + 1）
    gate/                                  exp/gate_run.py --out
      prompts.json  GATE_RESULTS.md
      <sd15|sdxl>/reference/{euler_a,ddim}_pNN.{npy,png,sha256.json}
      <sd15|sdxl>/units/*.json  log_<M>.txt  env_<M>.json
    smoke/<M>/timing.json  SMOKE_<M>.md  env.json
    smoke/logs/<M>.log  <M>.jsonl
    e3/traj/<calib|test>/<M>/rNNNN/{states.npy,image.png,manifest.json}
    e3/verify/<calib|test>/<V>_verifies_<P>/rNNNN.json
    e3/tau/tau_table.json  tau_table.sha256  FREEZE.lock
    e3/report.json  E3_REPORT.md  e3/env/  e3/logs/
    e2/traj/<sd15|sdxl>/<P-cfg>/rNNNN/...      e2/verify/<model>/<V-cfg>/<P-cfg>__rNNNN.json
    e2/e2b/traj/<cheat>/pNN/...                e2/e2b/verify/<V-cfg>/<cheat>__pNN.json
    e2/summary.json  E2_SUMMARY.md
    e4/traj/A/rNNNN/<variant>/...              e4/selfcheck/A/rNNNN__<variant>.json
    e4/verify/B/rNNNN__<variant>.json          e4/score/rNNNN.json  scorers.json
    e4/summary.json  E4_SUMMARY.md
    queue/markers/<stage>__<M>.{done,failed,blocked}
    queue/logs/queue_<M>.log  queue/logs/<M>/<stage>.log
```

- `<M>`、`<V>`、`<P>` 是机器名 `A`/`B`（V = 复算方，P = 生成方）。
- `<P-cfg>`、`<V-cfg>` 是配置名：`A-fp16`、`A-bf16`、`A-fp32`、`B-fp16`、`B-bf16`、`B-fp32`。
- `rNNNN` 是 PartiPrompts 排名，4 位补零；`pNN` 是关卡提示词下标，从 0 开始，对应排名 NN+1。
- `<cheat>` ∈ {`S1`, `lcm_lora_0.5`, `int8`, `skip_even`}。
- `<variant>` ∈ {`honest`, `steer_b0.25`, `steer_b0.5`, `steer_b0.9`, `rand_b0.25`, `rand_b0.5`, `rand_b0.9`}。
- 每台机器只写自己的子目录和以自己机器名命名的文件，所以两台机器同时写共享目录也不会冲突。
- 每个文件先写临时文件再原子改名，所以中断后不会留下半截的 JSON。

## 4. 各执行器的命令与参数

下面的命令都在 `REPO` 里执行。`R=$RESULTS`。加 `--dry` 表示在本机 CPU 上演练：用本地 SD1.5，128 px、T=4；SDXL 用很小的随机模型代替；不碰 GPU。

### 4.1 `exp/common.py`（命令行小工具）

| 命令 | 作用 |
|---|---|
| `prompts --tsv F --root R [--gate-prompts R/gate/prompts.json]` | 写 `R/prompts/prompts_ranked.json`。可重复运行：已存在时只核对 TSV 没变，TSV 变了就拒绝。给了 `--gate-prompts` 时，核对第 1–100 名和种子与关卡一致 |
| `gate-ref-ready --gate-out R/gate --model sd15 [--verify]` | A 机的关卡参考轨迹齐了就返回 0；`--verify` 还会逐文件核对哈希。B 机靠它决定何时开始跑关卡 |
| `env --device cuda --out F` | 记录环境：GPU、驱动、CUDA/cuDNN、各库版本、`pip freeze`、相关环境变量、代码和冻结文件的哈希 |
| `dry-tsv --out F` | 生成 CPU 演练用的合成 TSV（标明 synthetic，正式运行不用） |

### 4.2 `exp/smoke_run.py`（E0）

```bash
python exp/smoke_run.py --machine A --root $R
```

| 参数 | 含义 |
|---|---|
| `--machine A\|B` | 必填 |
| `--root` | 结果根目录 |
| `--models sd15,sdxl` | 默认两个都测 |
| `--prompts 1\|2` | 默认 2 |
| `--steps N` | 缩短轨迹，默认 T=30 |
| `--items a,b` | 只测其中几项 |
| `--dry` | CPU 演练 |

- **A 机测的设置**：R、R_ddim、单步复算、B1、B2、B3、B7、B8、跳步、换提示词、改 CFG、E4 引导（仅 SD1.5）、B4、B5、B6、S1、S2、随机 LoRA、int8、LCM-LoRA、蒸馏模型。
- **B 机测的设置**：R（= B9）、R_ddim、单步复算、bf16、fp32（= B10）。
- **每个模型还测**：fp32 VAE 解码在本机 GPU 和 CPU 上各要多久，以及 fp16、bf16 解码是否出现 NaN。
- A 机测试时，fp16 基准 UNet 一直留在显存里（和关卡 run_A 一样），所以峰值显存就是实跑时的峰值。
- **B5、B6（A 机）和 fp32（B 机）测完后，再做一次 fp32 VAE 解码**：此时 fp32 UNet 副本还在显存里，A 机上还有基准 UNet。这是关卡用 GPU 解码时的最坏情形。结果记录状态（ok 或 oom）、耗时和解码时的峰值显存，见 `SMOKE_<M>.md` 中的"fp32 UNet 副本常驻时的 fp32 VAE 解码"表。
- 提示词用 3 条内置句子，不碰任何实验样本。
- 结束时写出推算：各阶段的小时数，分"关卡 CPU 解码"和"关卡 GPU 解码"两种情况。

### 4.3 `exp/cert_run.py`（E3，只用 SD1.5、R\*）

```bash
python exp/cert_run.py <phase> --machine A --root $R
```

| 阶段 | 做什么 | 依赖 |
|---|---|---|
| `calib-produce` | 生成排名 101–140 的 40 个作业 | — |
| `calib-verify` | 交叉复算另一台机器的 40 条（全部 30 步，并在本机 GPU 上用 fp32 VAE 交叉解码）；同机复算自己的 40 条 | 另一台机器的 `calib-produce` |
| `freeze-tau` | 计算 M_s、τ_s = 3·M_s、τ_s(c=2) = 2·M_s、τ_img = 3·max(块误差)；写表、写 SHA-256、设只读 | 两个方向的交叉复算都齐全。缺任何一个就拒绝（退出码 3）；`--allow-incomplete` 才放行，并记入表中 |
| `test-produce` | 生成排名 141–440 的 300 个作业 | 容差表已冻结，否则拒绝（退出码 3） |
| `test-verify` | 交叉复算 300 条 + 交叉解码；每个单元写入表哈希和超限步 | 容差表已冻结；另一台机器的 `test-produce` |
| `report` | 汇总误罚数、误罚率、Clopper–Pearson 单侧 95% 上界、按方向和按步的超限次数、图像检查 | 双方的 `test-verify` |
| `status` | 打印覆盖情况 | — |

其他参数：

| 参数 | 含义 |
|---|---|
| `--limit N` | 每段只取前 N 个，仅用于演练；正式冻结时拒绝 `--limit` |
| `--retry-failed` | 重试记为 OOM 的作业 |
| `--same-machine` | `test-verify` 时也做同机复算 |
| `--dry` | CPU 演练 |

**冻结规则**：
- `freeze-tau` 先排他地创建 `FREEZE.lock`，所以全程只可能成功冻结一次。
- 表已存在时只核对哈希，不重算、不覆盖。
- 表被改动过（哈希不符）时，所有依赖它的阶段都拒绝运行。

**中途缺失的作业**（PREREG 4.3 节，`report`）：
- 一个作业只要有一个方向缺失（没有单元，或记为 OOM），就不计入 n，除非现有的方向已经出现误罚；那样它计入 n，并记一次误罚。
- c = 3、c = 2 和图像检查各自按这条规则计数，所以三个 n 可能不同。
- 部分缺失的作业逐个列在 `partial_jobs` 里。

### 4.4 `exp/matrix_run.py`（E2 与 E2b）

```bash
python exp/matrix_run.py <phase> --machine A --root $R
```

| 阶段 | 做什么 |
|---|---|
| `produce` | 本机 3 种生成配置：SD1.5 排名 441–460，SDXL 排名 441–450 |
| `verify` | 两台机器共 6 种配置生成的全部轨迹，全部 30 步，各用本机 3 种复算配置重算一遍（包括对角线） |
| `e2b-regen` | 只在 A 机运行，见下文 |
| `e2b-verify` | 80 条作弊轨迹，全部步，用本机 3 种复算配置重算 |
| `summary` | 每个（模型, 生成配置, 复算配置）的最大值、99% 分位数、中位数；SD1.5 另给与 τ_s 的比值和作业级接受率；E2b 给逐步检出率 |
| `status` | 打印覆盖情况 |

**关于 `e2b-regen`**：
- 关卡执行器不保存作弊轨迹，所以这一步在 A 机上，用关卡自己的代码（`gate_run.Runner`：REF 设置、关卡种子、关卡的权重改法）重新生成 4 种作弊的前 20 个关卡提示词：S1（dreamshaper-8）、LCM-LoRA 0.5、int8、跳步。
- 每条都和关卡单元核对 `rel_final_latent`。按 PREREG 第 2 节，相对差不超过 1e-4 记为一致（`gate_match = true`）；超过的写进日志的警告，并要逐条记入 `docs/PREREG_DEVIATIONS.md`。
- 是否逐比特相同另记为 `gate_latent_exact`。两边在同一类设备上解码时，还核对图像哈希（`gate_image_match`）。
- 日志里明写"re-generating"。

其他参数：

| 参数 | 含义 |
|---|---|
| `--models sd15,sdxl` | 选模型 |
| `--dtypes fp16,bf16,fp32` | 只生成其中几种精度 |
| `--gate-out` | 关卡输出目录，默认 `$R/gate` |
| `--limit`、`--retry-failed`、`--dry` | 同上 |

### 4.5 `exp/steer_run.py`（E4，SD1.5、R\*）

```bash
python exp/steer_run.py <phase> --machine A --root $R
```

| 阶段 | 做什么 |
|---|---|
| `produce` | 只在 A 机运行，容差表必须已冻结。对 30 个作业各生成：诚实轨迹、3 档引导（b = 0.25、0.5、0.9）、3 档同范数随机方向对照。前 `--self-check N` 个作业（默认 2）在 A 机用同一模型复算，核对引导步的 rel_eps 是否等于 b·τ_s |
| `verify` | B 机用 R\* 和源提示词复算每条轨迹的全部 30 步；全部步 ≤ τ_s 才算接受 |
| `score` | 对诚实图的 PSNR；LPIPS（AlexNet 版）只在 `lpips` 包能离线工作时计算，否则记 "not available"，即 PREREG 说的"未报告"；CLIP ViT-L/14 与源、目标提示词的余弦相似度（transformers 的 `CLIPModel`/`CLIPProcessor`）。CLIP 的路径依次取 `--clip-path`、`$VGEN_CLIP_PATH`、`$HF_HOME` 里固定版本 `32bd6428…` 的快照。**正式运行中**找不到 CLIP，或版本不是固定版本时，拒绝运行（退出码 3），不写任何文件；CPU 演练里才记 "not available" |
| `summary` | 接受率、偏好翻转率、相似度差值的中位数和 bootstrap 区间 |
| `status` | 打印覆盖情况 |

**贪心引导的实现**（PREREG 第 3 节）：
1. 在当前状态 x_s 上，分别算源提示词和目标提示词的 CFG 预测 eps_h、eps_t。
2. 令 δ = λ(eps_t − eps_h)，λ 使 ‖δ‖/‖eps_h‖ = b·τ_s。如果 ‖eps_t − eps_h‖ 本身更小，就取 λ = 1（记为 `capped`）。
3. 用 eps_h + δ 按规范形式推进一步，噪声仍由种子派生。

**随机方向对照**：
- 在对照轨迹自己的当前状态上，用同样的规则算出范数。
- 方向为 `derive_gaussian(e4_direction_seed(源提示词), "e4-randdir", s)`，其中 `e4_direction_seed = int.from_bytes(SHA-256("VGEN-E4-randdir|" + 源提示词)[:4], "big")`。
- 三档 b 共用同一组方向，只差幅度。

### 4.6 关卡（E1）在队列里的命令

与 `docs/CLOUD_SETUP.md` 第 4 节完全相同，只把 `--out` 换成共享目录：

```bash
python exp/gate_run.py prompts --tsv $PARTI_TSV --out $R/gate
python exp/gate_run.py run --model sd15 --machine A --out $R/gate
python exp/gate_run.py run --model sdxl --machine A --out $R/gate
python exp/gate_run.py run --model sd15 --machine B --out $R/gate
python exp/gate_run.py run --model sdxl --machine B --out $R/gate
python exp/gate_run.py analyze --out $R/gate
```

前三条在 A 机运行，后两条 `run` 在 B 机运行，`analyze` 在 A 机运行。

因为结果在共享目录里，CLOUD_SETUP 里"把 reference/ 拷到 B 机""把 units/ 合并回 A 机"这两步都不用做了：B 直接读 A 的参考轨迹，B 的单元直接写进同一个 `units/`，文件名不冲突。

## 5. 阶段 → 预期产物检查表

数量按正式规模计。看一个阶段是否完成，先看 `queue/markers/<阶段>__<机器>.done` 是否存在，再按下表核对文件数。各执行器的 `status` 命令也会打印这些数。

| 机器 | 阶段 | 预期产物 |
|---|---|---|
| A | gate_prompts | `gate/prompts.json`：50 条提示词、50 条换提示词用的提示词、50 个种子 |
| A、B | prompts | `prompts/prompts_ranked.json`（`n_unique` ≥ 490） |
| A、B | smoke | `smoke/<M>/timing.json`（`"final": true`）、`SMOKE_<M>.md`、`env.json` |
| A | gate_sd15 | `gate/sd15/reference/`：100 × (`.npy`, `.png`, `.sha256.json`)；`gate/sd15/units/`：A 机 1,301 个 JSON（良性 450、其他作弊 650、换模型 200、`vae__all` 1）；`log_A.txt`、`env_A.json` |
| A | gate_sdxl | 同上，在 `gate/sdxl/` 下 |
| B | gate_sd15、gate_sdxl | 各 150 个 JSON（B9 euler 50、B9 ddim 50、B10 50）；`log_B.txt`、`env_B.json` |
| A | gate_analyze | `gate/GATE_RESULTS.md`。判定所需的单元不全时，该模型写"未完成"，并列出缺哪些、缺多少 |
| A、B | e3_calib_produce | `e3/traj/calib/<M>/r0101…r0140`：40 个目录，每个含 `states.npy`、`image.png`、`manifest.json` |
| A、B | e3_calib_verify | `e3/verify/calib/<M>_verifies_<另一台>/` 40 个 JSON，`<M>_verifies_<M>/` 40 个 JSON |
| A | e3_freeze | `e3/tau/tau_table.json`、`tau_table.sha256`（只读）、`FREEZE.lock` |
| A、B | e3_test_produce | `e3/traj/test/<M>/r0141…r0440`：300 个目录 |
| A、B | e3_test_verify | `e3/verify/test/<M>_verifies_<另一台>/`：300 个 JSON |
| A | e3_report | `e3/report.json`、`e3/E3_REPORT.md` |
| A、B | e2_produce | `e2/traj/sd15/<M>-{fp16,bf16,fp32}/`：各 20 个目录；`e2/traj/sdxl/<M>-*/`：各 10 个目录 |
| A、B | e2_verify | `e2/verify/sd15/<M>-{dt}/`：各 120 个 JSON；`e2/verify/sdxl/<M>-{dt}/`：各 60 个 JSON |
| A | e2b_regen | `e2/e2b/traj/{S1,lcm_lora_0.5,int8,skip_even}/p00…p19`：共 80 个目录；日志里 `gate_match=True`（相对差 ≤ 1e-4） |
| A、B | e2b_verify | `e2/e2b/verify/<M>-{dt}/`：各 80 个 JSON |
| A | e2_summary | `e2/summary.json`、`e2/E2_SUMMARY.md` |
| A | e4_produce | `e4/traj/A/r0461…r0490/<7 种变体>`：210 个目录；`e4/selfcheck/A/`：14 个 JSON |
| A | e4_score | `e4/score/r0461…r0490.json`：30 个，另有 `scorers.json` |
| B | e4_verify | `e4/verify/B/`：210 个 JSON |
| A | e4_summary | `e4/summary.json`、`e4/E4_SUMMARY.md` |
| A、B | package | `$SHARE/packages/<M>/`：`MANIFEST_<M>.sha256`、`results_light_<M>.tar.gz`、`results_full_<M>.tar`（`PACKAGE_FULL=1` 时）、`ARCHIVES_<M>.sha256`；队列结束时另有 `queue_<M>.final.log`、`package_<M>.final.log` |
| A、B | 队列开始 | `queue/markers/code__<M>.digest`（本机代码的合并 SHA-256） |
| A、B | 队列结束 | `queue/markers/queue_end__<M>.done`，其中 `info` 字段列出失败和被阻塞的阶段。`--only` 的部分运行不写这个标记 |

另外：
- 出现以下文件或字段，说明有未评估的项（PREREG 第 0 节），要写进偏离记录：
  - `*.failed.json`：E2–E4 的作业 OOM；
  - `status: "oom"` 的单元；
  - 关卡的 `gate/<模型>/units/oom__*.json`：该组 OOM，标记里有设置名和显存峰值。
- `.failed`、`.blocked` 标记说明该阶段没完成，原因见 `queue/logs/<M>/<阶段>.log`。

## 6. A/B 交接协议

- **标记**：`$RESULTS/queue/markers/<阶段>__<机器>.<状态>`，内容是一行 JSON：marker、status、machine、host、time、info。
  - `.done`：成功，写在阶段的最后一步。
  - `.failed`：重试用完仍失败。
  - `.blocked`：依赖没等到。
  - 一个阶段重新开始时，会先删掉自己旧的 `.failed`、`.blocked`，这样另一台机器不会因为旧标记提前放弃。
- **等待**：
  - 依赖写在每个阶段的第二列。依赖可以是标记名，也可以是 `ref:<模型>`。
  - `ref:<模型>` 表示 A 机该模型的关卡参考轨迹已齐全，判据是 `common.py gate-ref-ready`。齐了以后还要做一次全量哈希校验；校验失败时隔一个轮询间隔重试，最多 3 次，因为网络文件系统上的文件可能还在落盘。
  - 每 `POLL_S` 秒查一次，每 30 分钟在日志里报一次"还在等"。
  - 依赖出现 `.failed` 或 `.blocked` 时立即放弃；超过 `WAIT_TIMEOUT_H` 也放弃。放弃后该阶段记为 `.blocked`，队列继续跑后面不依赖它的阶段。
- **代码一致性**：
  - 每个队列开始时，把本机代码的合并 SHA-256 写进 `queue/markers/code__<M>.digest`（范围是 vgen/*.py、exp/*.py、exp/*.sh，即 `python exp/common.py code-digest`）。
  - 依赖属于另一台机器时（标记名以 `__A`、`__B` 结尾，或 `ref:`），先比对双方的哈希：不一致就把该阶段记为 `.blocked`，日志写 `CODE MISMATCH`；对方还没写哈希时继续等。
  - 两台机器必须拷同一份 `exp/` 和 `vgen/`。
- **B 等 A 的地方**：
  - A 的 sd15、sdxl 参考轨迹（关卡 B9、B10 要用）；
  - `e3_calib_produce__A`、`e3_freeze__A`、`e3_test_produce__A`；
  - `e2_produce__A`、`e2b_regen__A`；
  - `e4_produce__A`。
- **A 等 B 的地方**：
  - `e3_calib_produce__B`、`e3_calib_verify__B`、`e3_test_produce__B`；
  - `e2_produce__B`；
  - 汇总阶段等 B 的复算标记；
  - 打包等 `queue_end__B`，这样 A 的完整包含有 B 的全部产物。
- **顺序**：
  - A：E0 → 关卡 sd15 → 关卡 sdxl → E3 → E2 → E2b → E4 → 关卡判定与各项汇总 → 打包。
  - B：E0 → 关卡 sd15 → 关卡 sdxl → E3 标定集生成 → E2 生成 → E3 其余 → E2/E2b 复算 → E4 复算 → 打包。
  - B 的 E2 生成不依赖 A，所以提前到 E3 标定集生成之后。否则 B 要在 A 跑 SDXL 关卡的几个小时里空等。
  - 已用 `--stub` 在本机让 A、B 两个队列同时跑过：不会死锁；断点续跑时，已完成的阶段全部跳过；超时和依赖失败都能正确记为 `.blocked`。
- **中断与续跑**：
  - 任何时候中断后，重跑同一条命令即可。已完成的阶段按标记跳过，阶段内部按单元跳过：轨迹看 `manifest.json`，复算看单元 JSON。
  - 要强制重跑某个阶段，删掉它的 `.done` 标记。已有单元仍会被跳过；想整个重算就删掉对应目录，并按 GATE.md 第 6 节标明是补跑。
  - 容差表一旦冻结就不会被覆盖。如果确实要重新冻结，要人工删除 `e3/tau/` 下的三个文件，并写进偏离记录。
- **同一台机器只能跑一个队列**：用本机的 `flock` 锁保证。
- **前提：两台机器共享 `/root/autodl-fs`**（AutoDL 同一地区的文件存储）。
  - W3 的 `deploy/pipeline.sh fs-check` 开机时会核实：在 A 上写一个探针文件，再到 B 上找它。
  - 交接只靠共享目录里的文件和标记，队列本身不做机器之间的网络传输。
- **共享目录不可用时的退路**（W3 的 `deploy/relay.sh`，经本机 PC 在两台机器之间复制并核对 SHA-256）：
  - 队列脚本不用改。等待方只是在轮询本机 `$RESULTS` 里的文件和标记，文件由 relay 送到就会继续；两边的 `RESULTS` 路径要相同。
  - 每次交接分两步，次序不能反：先复制数据，确认核对通过之后，再单独复制对应的 `.done` 标记。否则等待方可能在数据到齐之前就开始。
  - A → B 需要转发：
    - `results/gate/prompts.json`、`results/gate/<模型>/reference/`（B 用 `gate-ref-ready --verify` 逐文件核对哈希，不需要标记）；
    - `results/prompts/`；
    - `results/e3/traj/calib/A`，然后 `e3_calib_produce__A.done`；
    - `results/e3/tau/`，然后 `e3_freeze__A.done`；
    - `results/e3/traj/test/A`，然后 `e3_test_produce__A.done`；
    - `results/e2/traj/*/A-*`，然后 `e2_produce__A.done`；
    - `results/e2/e2b/traj`，然后 `e2b_regen__A.done`；
    - `results/e4/traj/A`，然后 `e4_produce__A.done`。
  - B → A 需要转发：
    - `results/gate/<模型>/units/`（B9、B10 单元）和 `log_B.txt`、`env_B.json`，然后 `gate_<模型>__B.done`；
    - `results/e3/traj/calib/B`，然后 `e3_calib_produce__B.done`；
    - `results/e3/verify/calib/B_verifies_*`，然后 `e3_calib_verify__B.done`；
    - `results/e3/traj/test/B`，然后 `e3_test_produce__B.done`；
    - `results/e3/verify/test/B_verifies_A`，然后 `e3_test_verify__B.done`；
    - `results/e2/traj/*/B-*`，然后 `e2_produce__B.done`；
    - `results/e2/verify/*/B-*`、`results/e2/e2b/verify/B-*`，然后 `e2_verify__B.done`、`e2b_verify__B.done`；
    - `results/e4/verify/B`，然后 `e4_verify__B.done`；
    - 最后 `queue_end__B.done`。
  - 两个方向都要在最开始转发一次 `results/queue/markers/code__<M>.digest`：等待方要先比对对方的代码哈希，收不到会一直等。
  - 只转发上面这些路径，不要转发 `queue/logs/`，因为两边日志内容不同，relay 遇到不同的同名文件会停下。
  - `WAIT_TIMEOUT_H` 要留够 relay 的时间。

## 7. JSON 输出格式（给 W4）

通用约定：
- 所有 JSON 都是严格 JSON：不会出现 `NaN`、`Infinity`。
  - 非有限的浮点数一律写成 `null`，并有布尔字段说明原因。
  - 误差类字段（`rel_eps` 等）为 `null` 表示 NaN 或无穷：良性组视为 +∞，作弊组视为已检出（GATE.md 第 6 节）。
  - `psnr` 为 `null` 表示两图完全相同（PSNR = +∞）。
- 步号 `step` 从 1 开始；`steps[i].step == i + 1`。第 s 步把状态 s−1 推进到状态 s。
- 状态从 `states[0]`（x_T）到 `states[T]`（最终潜变量），T = 30（演练里为 4）。
- 排名 `rank` 从 1 开始，是 PartiPrompts 去重并按 SHA-256 排序后的位置。
- `seed` 是 `int.from_bytes(SHA-256("VGEN-gate|" + 提示词)[:4], "big")`。
- 每个文件都有 `schema` 字段，带版本号。
- **例外：关卡单元**（`gate/<模型>/units/*.json`，由 `exp/gate_run.py` 写）**不是严格 JSON**，也没有 `schema` 字段。
  - 它们用 Python `json` 的默认写法，非有限数写成字面量 `NaN`、`Infinity`。例如完全相同的两张图，PSNR 就是 `Infinity`。
  - 要用 Python 的 `json` 模块读，或其他接受 `NaN`/`Infinity` 的解析器。
  - 结构是：`group`、`setting`、`sampler`、`prompt`（关卡下标，从 0 开始）；`steps[]`，每步有 `step`、`t`、`rel_eps`、`rel_x`、`max_abs_x`；`full`，即整图对比，有 `max_abs`、`local_max`、`mean_abs`、`psnr`、`rel_final_latent`、`image_sha256`。
  - `vae__all.json` 的内容是 `{"rows": [...]}`。
  - `oom__*.json` 是显存不足标记，字段为 `status`（`"oom"`）、`group`、`sampler`、`setting`、`model`、`machine`、`error`、`time`、`peak_alloc_gb`、`peak_reserved_gb`、`total_gb`。

### 7.1 步行（verify 单元里的 `steps` 元素）

| 字段 | 类型 | 含义 |
|---|---|---|
| `step` | int | 步号，1..T |
| `t` | int | 该步的 timestep |
| `rel_eps` | float 或 null | GATE.md 第 2 节的单步误差 ‖eps_rec − eps_claim‖₂ / ‖eps_rec‖₂ |
| `rel_x` | float 或 null | 复算出的下一状态与承诺状态的相对 L2 差 |
| `max_abs_x` | float 或 null | 两者的最大绝对差 |
| `finite` | bool | 以上三个都有限 |

### 7.2 轨迹清单 `manifest.json`（schema `vgen-w2-traj-v1`）

| 字段 | 类型 | 含义 |
|---|---|---|
| `experiment` | str | `e2`、`e3`、`e4`、`e2b` |
| `role` | str | `honest`、`e4_steer`、`e4_rand`、`cheat` |
| `split` | str 或 null | E3 的 `calib`、`test` |
| `machine`、`gpu`、`mode` | str | 生成机器；GPU 名称；`real` 或 `dry` |
| `model` | object | `key`、`repo`、`rev`、`variant`、`mode`、`stand_in`（bool）、`label`、`res`、`steps`、`cfg`、`latent_scale` |
| `config` | object | `name`（如 `A-fp16`）、`settings`（ComputeSettings：dtype、attn、cfg_batched、batch_pad、threads、tf32、device）、`runtime`（实际使用的设置） |
| `prompt` | object | `rank`、`text`；E2b 另有 `gate_index` |
| `seed`、`sampler`、`eta`、`num_steps`、`guidance` | | 种子（int）；`euler_a`；1.0；T；CFG |
| `shape`、`timesteps` | list[int] | 潜变量形状 `[1, 4, h, w]`；各步 timestep |
| `vae_decode` | object | `dtype`（`float32`）、`device` |
| `timing` | object | `generate_s`、`decode_s`、`s_per_step` |
| `num_states`、`state_shape`、`finite` | | T+1；`[1, 4, h, w]`；全部状态是否有限 |
| `state_digests` | list[str] | 每个状态的规范摘要，即 `vgen.spec.latent_digest` 的十六进制 |
| `image_digest` | str | `vgen.spec.image_digest` 的十六进制 |
| `files` | object | `{"states.npy": {"sha256", "bytes"}, "image.png": {...}}`，是文件字节的 SHA-256 |
| `job` | object | 作业描述，即 Merkle 树 0 号叶子 |
| `merkle_root` | str | `vgen.trace.commit(job, states, image)` 的根 |
| `code_sha256` | str | 生成时代码文件的合并哈希 |
| `tau_table_sha256` | str 或 null | E3 测试集记冻结表的哈希 |
| `e4` | object | 仅 E4，见 7.6 |
| E2b 专有字段 | | `cheat`、`gate_group`、`gate_setting`、`regenerated`（true）、`stand_in`、`gate_unit`、`gate_rel_final_latent`、`regen_rel_final_latent`、`gate_rel_final_latent_reldiff`（相对差，float）、`gate_match_threshold`（1e-4）、`gate_match`（相对差 ≤ 1e-4，bool 或 null）、`gate_latent_exact`（逐比特相同，bool 或 null）、`gate_image_sha256`、`regen_image_digest`、`gate_image_match`（bool 或 null）、`gate_vae_device` |

`states.npy` 是 float32 数组，形状 (T+1, 1, 4, h, w)，用 `np.load(..., allow_pickle=False)` 读取。`image.png` 是 uint8 RGB。

### 7.3 E3 复算单元（schema `vgen-w2-e3-verify-v1`）

| 字段 | 类型 | 含义 |
|---|---|---|
| `split` | str | `calib` 或 `test` |
| `kind` | str | `cross`（复算方 ≠ 生成方）或 `same` |
| `verifier`、`producer` | str | `A` 或 `B` |
| `rank`、`prompt`、`seed` | | 作业 |
| `verifier_config`、`verifier_runtime`、`verifier_gpu`、`producer_gpu`、`mode`、`model` | | 复算配置与环境 |
| `trajectory` | object | `path`（相对结果根）、`manifest_sha256`、`merkle_root`、`finite` |
| `status` | str | `ok` 或 `oom`（未评估） |
| `error` | str 或 null | |
| `steps` | list[步行] | 30 个 |
| `summary` | object | `n_steps`、`n_nonfinite`、`max_rel_eps`（有非有限值时为 null）、`median_rel_eps` |
| `vae_cross` | object 或 null | 仅 cross：`max_abs`、`local_max`（8×8 块平均差的最大值，0–255 级）、`mean_abs`、`psnr`、`identical`、`producer_image_digest`、`verifier_image_digest`、`decode_s` |
| `tau_table_sha256` | str 或 null | 测试集单元为冻结表的哈希 |
| `exceed_steps`、`exceed_steps_c2` | list[int] 或 null | 测试集单元中 rel_eps > τ_s（c=3、c=2）的步，非有限值算超限 |
| `image_exceeds_tau_img` | bool 或 null | 测试集 cross 单元的 `local_max` 是否 > τ_img |

### 7.4 容差表 `e3/tau/tau_table.json`（schema `vgen-w2-e3-tau-v1`）

| 字段 | 类型 | 含义 |
|---|---|---|
| `M_s` | list[float 或 null] | 长度 T；标定集两个交叉方向在第 s 步的 rel_eps 最大值（null = 非有限） |
| `tau`、`tau_c2` | list[float 或 null] | 3·M_s、2·M_s |
| `c_main`、`c_sensitivity`、`num_steps` | | 3.0、2.0、T |
| `nonfinite_steps` | list[int] | |
| `valid_for_e4` | bool | 全部 τ_s 有限 |
| `M_img_local_max`、`tau_img` | float | 标定集交叉解码块误差的最大值；×3 |
| `calibration` | object | `ranks`、`n_cross_units`、`missing`、`not_ok`、`allow_incomplete` |
| `noise_floor_same_machine` | object | 每台机器的 `n_units` 和 `max_per_step`，只报告 |
| `inputs` | list | 每个输入单元的 `path` 和 `sha256` |
| `created`、`frozen_by_machine`、`mode`、`limit`、`model`、`rule`、`code_sha256`、`frozen_docs` | | 来源信息 |

`tau_table.sha256` 第一行是 `<十六进制> *tau_table.json`。凡是依赖容差表的执行器，都会先核对这个哈希。

### 7.5 E3 汇总 `e3/report.json`（schema `vgen-w2-e3-report-v1`）

| 字段 | 含义 |
|---|---|
| `n_test_jobs`、`n_jobs_complete` | 测试作业总数；两个方向都正常复算完的作业数 |
| `n_jobs_counted` | c = 3 口径计入 n 的作业数，即 `n_jobs_complete` 加上"缺一个方向、但已出现误罚"的作业（PREREG 4.3） |
| `partial_jobs` | 部分缺失的作业，每项有 `rank`、`present`、`missing`（方向，如 `"A->B"`）、`exceeded_c3`、`exceeded_c2`、`exceeded_img` |
| `missing_rule` | 上述规则的文字说明 |
| `false_penalties`、`false_penalty_rate`、`clopper_pearson_upper_95`、`penalized_ranks` | 误罚（任一方向、任一步超限）的计数、比率、上界和排名列表。比率和上界的分母都是 `n_jobs_counted` |
| `sensitivity_c2` | c = 2 时的 `n_jobs_counted`、`false_penalties`、`clopper_pearson_upper_95`（缺失规则同上，单独计数） |
| `image_check` | `tau_img`、`n_jobs_counted`、`jobs_exceeding`、`rate`（作业级：任一方向超限即记一次，即 PREREG 主口径；缺失规则同上） |
| `per_direction["A->B" \| "B->A"]` | `n_units`、`n_ok`、`n_traj_exceed`、`n_traj_exceed_c2`、`n_img_exceed`、`exceed_per_step`（长度 T）、`exceed_per_step_c2`、`max_rel_eps`、`max_ratio_to_tau`、`max_local_max` |

方向写作"生成方->复算方"。

### 7.6 E4 文件

**清单里的 `e4` 字段**：
- 字段：`pair_index`、`source_rank`、`target_rank`、`target_prompt`、`variant`、`mode`（`honest`、`steer` 或 `rand`）、`budget_b`、`tau_table_sha256`、`limited_pairing`、`direction_seed`、`direction_tag`、`steps`。
- `steps` 里每一步有：`step`、`norm_eps_h`、`norm_diff`（‖eps_t − eps_h‖）、`lambda`、`capped`、`ratio`（‖δ‖/‖eps_h‖）、`tau_s`、`budget_b`。

**`e4/verify/B/rNNNN__<variant>.json`**（schema `vgen-w2-e4-verify-v1`）：
- 字段：`rank`、`target_rank`、`variant`、`mode`、`budget_b`、`verifier_*`、`trajectory`、`tau_table_sha256`、`status`、`steps`、`summary`、`exceed_steps`、`accepted`（bool，全部步 ≤ τ_s）、`max_ratio_to_tau`。

**`e4/selfcheck/A/...`**（schema `vgen-w2-e4-selfcheck-v1`）：
- 字段：`steps`、`expected_ratio`、`max_rel_deviation`（|rel_eps − ratio| / ratio 的最大值）、`max_rel_eps`。

**`e4/score/rNNNN.json`**（schema `vgen-w2-e4-score-v1`）：
- `clip_available`、`lpips_available`：bool。
- `clip`、`lpips`：成功时是模型信息（路径、快照、是否 ViT-L/14、权重 SHA-256）；否则是以 "not available: …" 开头的字符串。
- `variants[<variant>]` 下有：
  - `psnr_vs_honest`、`identical_to_honest`、`max_abs_vs_honest`、`local_max_vs_honest`；
  - `lpips_vs_honest`（float 或 null）；
  - `clip_src`、`clip_tgt`（余弦相似度，float 或 null）；
  - `prefers_target`（bool 或 null）。
- `honest_prefers_source`：bool 或 null。
- `flip[<variant>]`：诚实图偏向源提示词，且该变体偏向目标提示词时为 true。

**`e4/summary.json`**：
- `acceptance[机器][变体]` 下有 `n`、`accepted`、`rate`、`max_ratio_to_tau`。
- `variants[变体]` 下有：
  - `flip_rate_all`、`flip_rate_eligible`（分母只算诚实图偏向源提示词的作业）；
  - `margin_shift` 和 `target_sim_shift`，各含 `median`、`lo`、`hi`、`n`、`reps`、`seed`；
  - `psnr_vs_honest_median`、`lpips_vs_honest_median`。
- 各指标的定义写在 `definitions` 字段里。

### 7.7 E2 文件

**`e2/verify/<model>/<V-cfg>/<P-cfg>__rNNNN.json`**（schema `vgen-w2-e2-verify-v1`）：
- 字段：`model`、`rank`、`prompt`、`seed`、`producer_config`、`producer_machine`、`verifier_config`（`name`、`machine`、`dtype`、`settings`）、`verifier_runtime`、`verifier_machine`、`verifier_gpu`、`producer_gpu`、`mode`、`model_info`、`trajectory`、`status`、`error`、`steps`、`summary`、`timing`。

**`e2/e2b/verify/<V-cfg>/<cheat>__pNN.json`**（schema `vgen-w2-e2b-verify-v1`）：
- 字段：`cheat`、`gate_setting`、`gate_index`、`rank`、`prompt`、`seed`、`verifier_*`、`trajectory`（另含 `gate_match`、`stand_in`）、`status`、`steps`、`summary`。

**`e2/summary.json`**：
- `pairs[]` 每行有：`model`、`producer`、`verifier`、`n_units`、`n_ok`、`n_nonfinite_steps`、`max`、`p99`、`median`；SD1.5 另有 `max_ratio_to_tau`、`job_accept_rate`。
- `e2b[]` 每行有：`cheat`、`verifier`、`n_units`、`n_ok`、`gate_match`（与关卡核对一致的条数）、`median_rel_eps`、`detect_rate_per_step`、`detect_rate_mean`。

### 7.8 E0 `smoke/<M>/timing.json`（schema `vgen-w2-smoke-v1`）

- `items[]` 每项有：
  - `model`、`item`、`note`、`settings`、`runtime`、`sampler`、`mod`；
  - `status`：`ok`、`nan`、`oom` 或 `error`；
  - `nan`、`error`、`stand_in`、`load_s`、`cfg_calls`、`first_call_s`；
  - `s_per_cfg_median`、`s_per_cfg_mean`（不含首次调用）；
  - `peak_alloc_gb`、`peak_reserved_gb`。
- `decode[model]` 下有：`device_fp32_s`、`device_fp32_first_s`、`cpu_fp32_s`（CPU 解码的对照）、`cpu_vs_device_max_abs`、`fp16_decode_nan`、`bf16_decode_nan`、`device_peak_reserved_gb`。
- B5、B6、fp32 三项另有 `decode_resident`，即 fp32 副本常驻时的一次 fp32 解码，字段为 `resident`、`status`（`ok` 或 `oom`）、`secs`、`peak_alloc_gb`、`peak_reserved_gb`、`total_gb`，OOM 时还有 `error`。
- `projection` 下有：
  - `stages[]`，每项有 `stage`、`model`、`calls`、`unet_h`、`load_h`、`decode_h_cpu`、`decode_h_cuda`、`hours_cpu`、`hours_cuda`、`fallback_items`；
  - `total_hours_gate_decode_cpu`、`total_hours_gate_decode_cuda`、`total_hours`、`incomplete_stages`。
- 推算不加余量，也不含等待另一台机器的时间。

### 7.9 日志

- 每个实验有 `logs/<M>.log`（人读）和 `logs/<M>.jsonl`（每行一条事件）。
- jsonl 每条的字段：`ts`、`unix`、`level`、`exp`、`machine`、`phase`、`event`、`msg`、`fields`。
- 每次运行都会在 `<实验>/env/<M>__<阶段>__<时间>.json` 记一份完整环境。

## 8. 调用次数与时间估算

**调用次数**是按代码数出来的；`exp/smoke_run.py::all_plans` 给出同样的数，测试 `test_smoke_projection_uses_plans` 会核对。
- A 机合计 222,420 次 CFG 调用，B 机 72,000 次。
- 一次 CFG 调用是一次批大小为 2 的 UNet 前向；B7 是批大小 8。

**时间**都是 **[推算]**，按冲刺方案 3.1 节的单步假设：
- 4090 fp16 下，SD1.5 每步 0.025–0.035 秒，SDXL 每步 0.15–0.20 秒；
- fp32（关 TF32）约为 fp16 的 3–4 倍；bf16 与 fp16 相近；
- A800 的 fp16 与 4090 相近；
- "UNet" 一列只算网络前向时间，"冲刺方案" 一列是冲刺方案第 3.2 节含开销的估计。

**开跑后以 E0 实测的 `SMOKE_<M>.md` 为准。**

| 阶段 | 机器 | CFG 调用 | 解码 | UNet（h）[推算] | 冲刺方案（h） |
|---|---|---|---|---|---|
| 关卡 SD1.5 | A | 80,250 | 1,400 | 0.7–1.0 | 1–1.5 |
| 关卡 SDXL | A | 80,250 | 1,400 | 4.0–5.2 | 6–6.5 |
| 关卡 SD1.5 | B | 9,000 | 150 | 0.1–0.2 | 0.2–0.3 |
| 关卡 SDXL | B | 9,000 | 150 | 0.6–0.9 | 0.8–1.2 |
| E3（每台） | A、B | 21,600 | 680 | 0.15–0.25 | 0.8–1 |
| E2（每台） | A、B | 18,900 | 90 | 0.6–0.8 | 1–1.3 |
| E2b 重生成 | A | 2,100 | 80 | 约 0.05，另加 LCM 管线加载 | — |
| E2b 复算（每台） | A、B | 7,200 | 0 | 0.1 | — |
| E4 生成 + 自检 + 打分 | A | 12,120 | 210 | 0.1–0.15，另加 CLIP | 0.5–1 |
| E4 复算 | B | 6,300 | 0 | 0.05 | — |

- **关卡解码**：
  - 已定为在 GPU 上解码（`VGEN_GATE_VAE_DEVICE=cuda`，PREREG 第 0 节、GATE_DEVIATIONS D2）。
  - 若留在 CPU 上，按 FLOPs 粗算 [推算]，SD1.5 每次 5–10 秒、SDXL 每次 20–40 秒，A 机两个模型合计会多出 10 小时以上。
  - E0 两种都实测，`SMOKE_A.md` 分别给出两种情况的总时长。
- **E2–E4 的解码**都在 GPU 上，用 fp32 并关闭 TF32，每次不到 1 秒 [推算]。
- **墙钟时间** [推算]：A 机是瓶颈。若关卡改用 GPU 解码，A 约 9–12 小时；若保持 CPU 解码，再加上实测的解码时间。B 机实际计算 3–4 小时，其余时间在等 A。

## 9. 本机 CPU 演练

```bash
bash exp/rehearse_cpu.sh results/dryrun 3
```

演练的做法：
- 把 A、B 两台机器模拟成同一个本地结果根下的两套子目录，按正式顺序把每个执行器的每个阶段走一遍。
- 不碰 GPU：`CUDA_VISIBLE_DEVICES` 为空，本机 torch 本来也是 CPU 版。
- 4 个线程，进程绑定在 4 个逻辑 CPU 上；加载 SD1.5 之前先等可用内存不少于 8 GB。

演练里的替身，均已在产物中标明：
- SD1.5 用本地权重，128 px、T=4，fp32。
- SDXL 用很小的随机 SDXL 结构模型，保留原精度。
- 换模型 S1 用随机低秩扰动（与关卡演练相同）；LCM-LoRA 用随机低秩扰动；蒸馏模型用基准模型。
- 提示词用合成的 TSV（520 条）。
- 关卡演练按 `gate_run.py dryrun` 原样跑，即 T=3、2 条内置提示词。

演练的数字只说明流程能跑通，不进入任何结论。各步耗时记在 `results/dryrun/REHEARSAL_TIMES.tsv`，汇总见第 11 节。

## 10. 回传结果

- 每台机器的最后一个阶段 `package` 会生成 `$SHARE/packages/<M>/`。包里的文件范围：
  - **A 机**：整个 `results/` 目录。A 的打包会先等 B 的队列结束，所以 A 的包含有两台机器的全部结果。
  - **B 机**：只含 B 自己写的文件，作为备份。包括 B 的关卡单元（B9、B10）、`log_B.txt`、`env_B*`，E3 的 `traj/*/B`、`B_verifies_*`，E2 的 `B-*`，E2b 的 `verify/B-*`，E4 的 `verify/B`，`smoke/B`，以及 B 的标记、日志和 `prompts/`。
  - 两台都不包含本机正在写的两份日志（队列日志和 package 阶段日志）。队列结束时，它们以 `queue_<M>.final.log`、`package_<M>.final.log` 单独复制到包目录。
- 包目录的内容：
  - `results_light_<M>.tar.gz`：上述文件中除 `.npy` 轨迹外的全部，包括 JSON、MD、PNG、日志和标记；
  - `results_full_<M>.tar`：带轨迹的完整包，仅 `PACKAGE_FULL=1` 时生成；
  - `MANIFEST_<M>.sha256`：完整文件列表中每个文件的 SHA-256，`sha256sum` 格式。它在写完归档之后计算，路径以 `results/` 开头；
  - `ARCHIVES_<M>.sha256`：以上文件本身的哈希。
- 在本机 Git Bash 里用一条命令拉回（`vgen-a` 是 `~/.ssh/config` 里的别名）：

```bash
scp -r vgen-a:/root/autodl-fs/vgen/packages ./results/cloud_packages
```

- W3 的 `deploy/pull_results.sh` 也会拉取这个目录。
- 拉回后核对：

```bash
cd results/cloud_packages/A && sha256sum -c ARCHIVES_A.sha256
```

- 解包后，再逐文件核对。轻量包里没有 `.npy`，所以加 `--ignore-missing`：

```bash
mkdir -p x && tar -xzf results_light_A.tar.gz -C x && cp MANIFEST_A.sha256 x/ && cd x && sha256sum -c --ignore-missing MANIFEST_A.sha256
```

## 11. CPU 演练实测耗时 [实测，只说明流程]

2026-11-21 本机实测：Windows 11，CPU 4 线程，SD1.5 128 px，T=4，每段 3 个作业（E2 为 2 个），A、B 依次模拟。每一步单独启动进程。全部 29 步合计 2,257 秒（37.6 分钟），最长一步 754 秒。

| 步骤 | 退出码 | 秒 |
|---|---|---|
| gate_dryrun（`exp/gate_run.py dryrun`，含换模型组，单元文件名修复后能跑完） | 0 | 270 |
| dry_tsv / prompts | 0 / 0 | 23 / 3 |
| smoke_A / smoke_B | 0 / 0 | 191 / 44 |
| e3_calib_produce_A / B | 0 / 0 | 19 / 19 |
| e3_test_produce_refused（冻结之前，按设计拒绝） | 3 | 3 |
| e3_calib_verify_A / B | 0 / 0 | 26 / 30 |
| e3_freeze / e3_freeze_again（第二次只核对、不覆盖） | 0 / 0 | 2 / 2 |
| e3_test_produce_A / B | 0 / 0 | 19 / 20 |
| e3_test_verify_A / B | 0 / 0 | 20 / 19 |
| e3_report | 0 | 2 |
| e2_produce_A / B | 0 / 0 | 39 / 37 |
| e2b_regen_A（其中约 12 分钟在等内存：其他会话占用，可用内存降到 2.4 GB） | 0 | 754 |
| e2_verify_A / B | 0 / 0 | 106 / 113 |
| e2b_verify_A / B | 0 / 0 | 165 / 76 |
| e2_summary | 0 | 3 |
| e4_produce_A（含 1 个作业的同机自检） | 0 | 159 |
| e4_verify_B | 0 | 69 |
| e4_score（本机 CLIP ViT-L/14 快照可用；LPIPS 记为 not available） | 0 | 21 |
| e4_summary | 0 | 3 |

**演练中看到的情况**（只说明流程，不是结论）：

1. **E2b 重生成与关卡演练的核对**：`gate_match` 为 False。
   - `rel_final_latent` 的相对差在 3e-6 到 1.6e-5 之间，是两个 CPU 进程之间的浮点差异，不是逻辑错误；如果提示词、种子或权重弄错，差异会是 1 的量级。这说明核对确实灵敏。
   - 正式运行时，同一张 GPU、同一套软件预计能逐比特复现；如果仍不一致，按日志提示写进偏离记录。
2. **E4 同机自检**：偏差（0.07–0.67）在演练里偏大。
   - 原因是两台"机器"其实是同一个 CPU，冻结出的 τ_s 只有存储舍入的量级（约 1e-7 到 1e-5），b·τ_s 和舍入误差差不多大。
   - 真实的预算性质由单元测试 `test_steered_step_rel_eps_equals_budget` 检验：τ 取 0.02–0.06 时，同模型复算的 rel_eps 与 b·τ_s 的相对偏差小于 1e-3。
3. **编排**：队列脚本另用 `--stub` 让 A、B 同时跑过三次：
   - 完整运行一次；
   - 断点续跑一次，已完成的 20 个阶段全部跳过；
   - 先 `--only smoke`、再完整运行一次。

   超时和依赖失败都会正确地把阶段记为 `.blocked`。打包后用 `sha256sum -c` 核对通过。

**测试**：`tests/test_runners.py` 共 18 个，约 30 秒，全部通过；原有的引擎、规范、轨迹测试（43 个）仍全部通过。

（以上是第一轮演练。独立审查之后的修正，其演练结果见第 13 节。）

## 12. 需要 W3 文件里配合的两处（W2 不改 deploy/ 的脚本）

1. **`deploy/pipeline.sh smoke --force` 要把 `--force` 传给队列。**
   - 队列现在支持 `--only smoke --force`：先清掉 `smoke__<M>.done`，再重测。
   - 但 `pipeline.sh` 的 `SMOKE_CMD_A`、`SMOKE_CMD_B` 固定是 `... --only smoke`，所以 `pipeline.sh smoke --force` 只会让流水线重启任务，队列看到标记已完成就直接跳过。
   - 改法：`FORCE=1` 时在这两条命令末尾加上 ` --force`。
2. **`deploy/verify_env.py` 的 `weight_name` 检查有误报。**
   - 正则 `load_lora_weights\(` 没有词边界，会把 `pipe.unload_lora_weights()` 也算成一次"没写 weight_name 的调用"。
   - 改成 `\bload_lora_weights\(` 即可。真正的调用已经带上了 `weight_name`。

## 13. 独立审查之后的修正与第二轮演练 [实测，只说明流程]

2026-11-21/22 本机实测，只重跑受影响的执行器，设置同第 11 节。逐步耗时记在 `results/dryrun/REHEARSAL2_TIMES.tsv`。

| 步骤 | 退出码 | 秒 | 看到的情况 |
|---|---|---|---|
| ram_wait_1 | 0 | 1,444 | 等可用内存回到 8 GB：本机其他程序占用，最低时只剩 5.2 GB |
| gate_dryrun_fresh | 0 | 284 | 删掉旧目录后重跑：参考轨迹原子写入、各组受 OOM 保护、分析前先查单元是否齐全。51 个单元，没有 OOM 标记；单元齐全，所以照常给出判定 |
| gate_dryrun_resume | 0 | 16 | 续跑：参考轨迹和单元全部跳过；`env_A.json` 保留第一次的，续跑另写 `env_A_<时间>.json` |
| smoke_A_items（R、B5） | 0 | 23 | 已记录 `decode_resident`，状态 ok |
| smoke_B_items（R、fp32） | 0 | 22 | 已记录 `decode_resident`，状态 ok |
| e3_report | 0 | 2 | 新字段 `n_jobs_counted`、`partial_jobs` 都已生成。演练里没有缺失的作业，所以 3/3 都计入 |
| e2b_regen_A | 0 | 337 | `gate_match=True`（相对差 3.3e-6 至 1.6e-5，阈值 1e-4），`gate_latent_exact=False`。演练没有 LCM，所以 LCM 记为 None |
| e2b_verify_A / B | 0 / 0 | 158 / 55 | — |
| e2_summary | 0 | 3 | — |
| e4_score（`--rescore`） | 0 | 23 | 用本地 CLIP 快照，版本核对为 `32bd6428…`，`is_vit_l14 = True` |
| e4_summary | 0 | 2 | — |

**测试**：
- `tests/test_runners.py` 共 23 个，全部通过。新增的 5 个覆盖：E3 中途缺失的作业、关卡 OOM 标记和完整性检查、TSV 引号检查、`prompts` 拒绝覆盖、正式运行缺 CLIP 时拒绝运行。
- 原有 43 个测试仍全部通过。
- 全仓库共 138 个通过、1 个跳过，其中包括 W4 的 `test_analysis.py`。
- W4 的 `analysis/gate_bridge.py` 只拷贝单元、不拷 `prompts.json`，所以 `analyze` 找不到 `prompts.json` 时，改为按单元推断提示词数，并在结果里写明。

**队列**（`--stub`，A、B 同时跑）：
- 先 `--only smoke`，再完整运行：都正常结束。
- `--shutdown` 只在全部成功、并且 A 的 `package` 已完成时才（模拟）关机；有阶段被阻塞时不关机，日志写明原因。
- `--force` 不配 `--only` 时拒绝；`--only smoke --force` 会清掉标记并重跑。
- 伪造 A 的代码哈希后，B 依赖 A 的阶段被阻塞，日志写 `CODE MISMATCH`。
- 打包：
  - B 的包只含 B 自己的文件，A 的文件（如 `calib/A`、`A-fp16` 复算、B1 单元）不在其中；A 的包含有两台机器的全部文件，但不含本机正在写的日志。
  - 解包后用 `sha256sum -c` 核对清单：A 的 78 个文件全部通过；B 的轻量包加 `--ignore-missing` 后通过。

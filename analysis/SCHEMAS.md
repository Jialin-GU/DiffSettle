# W4 分析：输入格式、口径与输出约定

本文件是分析代码（`analysis/`）和实验执行器（W2）、论文（W5）之间的约定。代码里凡是依赖文件布局和字段名的地方，都集中在 `analysis/adapters.py`；W2 的最终格式如有出入，只改那一个文件。

## 1. 一条命令

```bash
# 真实数据（结果根目录只读，不往里写任何东西）
CUDA_VISIBLE_DEVICES= .venv/Scripts/python.exe analysis/run_all.py --results results
# 合成演练数据（tests/fixtures/analysis，全部是编造的，不是结果）
CUDA_VISIBLE_DEVICES= .venv/Scripts/python.exe analysis/run_all.py --fixtures
```

- 输出：`paper/generated/data/analysis_results.json`（全部数字），`paper/generated/data/GATE_RESULTS.md`（`exp/gate_run.py analyze` 的原样输出），`paper/generated/*.tex`（表格和 `numbers.tex`），`paper/figs/generated/*.pdf`（图）。
- 画图要 matplotlib，项目 `.venv` 没有。`run_all.py` 会调用另一个解释器跑 `analysis/make_figures.py`，查找顺序：`--plot-python`，环境变量 `VG_PLOT_PYTHON`，`F:/3D-front/3D-BENCHMARK/venv/Scripts/python.exe`。调用时加 `-I -B`，不往那个环境里写字节码或其他文件；matplotlib 的缓存目录指向系统临时目录。
- 常用开关：`--no-figures`；`--n-boot`（bootstrap 次数，默认 10000）；`--tau-table`（临时指定容差表，输出里会标明"不是 E3 的表"）；`--assume-saving skip_even=0.5`（假设的节省比例，输出里标明"假设、未实测"）；`--skip-gate-analyze`（不导入 torch）。
- 合成数据重新生成：`.venv/Scripts/python.exe -m analysis.fixtures`（固定随机种子，结果逐字节可复现）。

## 2. 结果根目录布局

**以 W2 的格式为准**（`docs/RUNNERS.md` 第 3、7 节，2026-11-21 定稿）。适配层自动识别两种布局：
- **W2 布局**（真实数据）：`e3/verify/<split>/<V>_verifies_<P>/rNNNN.json`、`e3/tau/tau_table.json`、`e2/verify/<model>/<V-cfg>/<P-cfg>__rNNNN.json`、`e2/e2b/verify/<V-cfg>/<cheat>__pNN.json`、`e4/verify/B/rNNNN__<variant>.json` 加 `e4/score/rNNNN.json`、`smoke/A/timing.json`。存在 `e3/verify/`、`e4/verify/` 等目录时自动按 W2 读。
- **W4 草案布局**（下图，合成数据 `tests/fixtures/analysis/` 用它）：只在没有 W2 目录时使用。

W2 格式与 W4 草案的对应关系（都在 `analysis/adapters.py` 里处理）：

| W2 | 本分析里的含义 |
|---|---|
| `rank` | 作业编号 `job`（`prompt` 字段在 W2 里是提示词文本，不用作编号） |
| E3 的 `producer`、`verifier` 为 `A`/`B` | 主档 R\*，即 `A_fp16`、`B_fp16` |
| E2 的 `producer_config`（`A-fp16`）、`verifier_config`（`{name, machine, dtype}`） | `A_fp16` 等 |
| `rel_eps: null`（严格 JSON） | 非有限值，按无穷大处理（诚实算超限，作弊算检出） |
| E3 单元里的 `vae_cross` | VAE 记录，`source` = 生成方机器 |
| `tau_table.json` 的 `M_s`、`c_main`、`tau_img`，`null` | `M`、`c`；`null` 记为无穷大 |
| `tau_table.sha256`（文件字节的哈希）与单元里的 `tau_table_sha256` | 两种摘要都认：W2 的文件哈希，或第 4.2 节的规范摘要 |
| E4 的 `variant`（`steer_b0.9`、`rand_b0.9`）、`mode`、`budget_b`、`target_rank` | `mode` = steer / random，`budget`，`target_job` |
| `e4/score/rNNNN.json` 的 `variants[<variant>]` | 该轨迹的 PSNR、LPIPS、CLIP；`variants.honest` 是诚实图的 CLIP；`psnr` 为 `null` 且 `identical_to_honest` 为真时记 +∞ |
| 示例图 | `<results>/<trajectory.path>/image.png` |
| `e3/traj/test/<M>/rNNNN/states.npy` | 若两台机器的轨迹都在，算逐状态的 A、B 差距（"单步复算 vs 整图重跑"图，最多取 100 个作业） |
| `smoke/A/timing.json` 的 `s_per_cfg_median` | 净节省 S_a 的主来源（PREREG 4.1）：作业耗时 = 每次 CFG 的秒数 × 每个作业的调用次数（跳步 15 次、其余 30 次），除以诚实作业的同样乘积；只有一次测量，没有区间，输出里标明"single measurement, no CI" |
| W1 的 `results/chain/costs.json`、`results/e2e/e2e_results.json`（项目里的真实文件，任何模式都读这里） | E5 成本表 `tab_cost*.tex` 和 `\vgGas*`、`\vgBlobs*`、`\vgCostPerImage*`；E8 的 `\vgDemoOutcome`。N = 100、1000 是"下界推算"（标 †），blob 费低于 EIP-7918 下限的价格标 \* |

W4 草案布局：

```
<results>/
  gate/                         exp/gate_run.py --out results/gate 的原有格式（E1）
    prompts.json
    sd15/units/*.json           每个"设置 × 提示词"一个文件
    sd15/timings.json           出图方 GPU 时间（W4 新定义，见 4.1）
    sdxl/...
  e3/sd15/
    tau_table.json              标定后、看测试集之前写定；tau_table.sha256 可选
    units/**/*.json|*.jsonl     标定集、测试集的复算单元
    vae/**/*.json               VAE 解码对比记录
    pairs/**/*.json             可选：A、B 两条完整轨迹逐状态的差距
  e2/<model>/units/**           诚实轨迹 × 6 种复算配置
  e2b/<model>/units/**          作弊轨迹 × 6 种复算配置
  e4/sd15/units/**              引导轨迹、随机方向对照、诚实图指标
  e4/sd15/images/**             可选：示例图（PNG）
```

- 目录名在 `adapters.EXPERIMENT_DIRS` 里，可以改。
- 每个目录下递归读取全部 `*.json`（一个对象、一个对象列表，或 `{"units": [...]}`）和 `*.jsonl`（每行一个对象）。文件名本身不参与解析，信息一律取自 JSON 字段。
- 带 `cheat`（或别名 `strategy`、`attack`）字段的单元，不论放在 `e2/` 还是 `e2b/`，都按 E2b 处理。

## 3. 通用的复算单元（check unit）

一个单元 = 一条轨迹被一种复算配置逐步重算一遍。

| 字段 | 类型 | 说明 |
|---|---|---|
| `schema` | 字符串 | 建议写 `"vgen.check_unit/1"`，不强制 |
| `experiment` | 字符串 | `E2` / `E2b` / `E3` / `E4` |
| `model` | 字符串 | `sd15` / `sdxl` |
| `job` | 整数 | 作业编号：PartiPrompts 排序后的序号（1 起，PREREG 的编号）。E2b 用关卡提示词的序号 |
| `producer` | 字符串 | 生成配置，如 `A_fp16`（见第 5 节） |
| `verifier` | 字符串 | 复算配置，如 `B_fp16` |
| `split` | 字符串 | 仅 E3：`calib` / `test`。缺省时按路径里的 calib/test，再按编号（101–140 / 141–440）推断 |
| `cheat` | 字符串 | 仅 E2b：作弊名，与关卡的设置名一致（`S1`、`lcm_lora_0.5`、`int8`、`skip_even`） |
| `mode`、`budget`、`target_job` | | 仅 E4，见 4.4 |
| `status` | 字符串 | 缺省为正常。`oom` / `error` / `not_evaluated` 等表示"未评估"，整条单元不参与计算，另行计数 |
| `tau_sha256` | 字符串 | 仅 E3 测试集：所用容差表的摘要（见 4.2） |
| `steps` | 列表 | 与 `vgen.engine.check_step` 相同：`[{"step": 1, "rel_eps": ..., "t": ..., "rel_x": ..., "max_abs_x": ...}, ...]`，步号从 1 起 |
| `rel_eps` | 列表 | `steps` 的紧凑写法：`[第1步, 第2步, ..., 第T步]` |

数值约定（与 GATE.md 第 6 节一致）：
- `rel_eps` 为 `NaN`、`Infinity` 或 `null`：记为"非有限值"，按无穷大处理。诚实轨迹上算超限（误罚），作弊轨迹上算"已检出"，并在所有输出里单独计数。
- 某一步没有记录：记为"缺失"，既不算通过也不算超限。只有 30 步都在、且没有超限的作业才算"通过"。
- 步号若是 0 起（0..T−1），读入时自动加 1，并在备注里写明。
- 同一个（作业、配置）出现两次（例如补跑）：逐步取较大值（保守），并在备注里写明。

## 4. 各实验的专门约定

### 4.1 E1 关卡与计时

- 单元格式就是 `exp/gate_run.py` 写的：`group`、`setting`、`sampler`、`prompt`（0 起的序号）、`steps`、`full`。分析时**不重写关卡判定**：先把单元复制到临时目录（文件名去掉 `:`、`/`），再原样调用 `exp/gate_run.py` 的 `analyze()`，从它的 Markdown 输出里取判定、分离比、逐步口径。只有画图数据和 GATE.md 第 5 节的"只报告"项（分位数口径、2 倍容差下的逐步检出率）是另算的。
- **计时**（PREREG 4.1）：主来源是 W2 的 E0 冒烟 `smoke/A/timing.json`（每次 CFG 的秒数 `s_per_cfg_median` × 每个作业的调用次数，见第 2 节）。只有在没有冒烟文件时，才退回 W4 草案定义的逐作业计时文件 `gate/<model>/timings.json`（输出里标明来源）：

```json
{"schema": "vgen.timings/1", "model": "sd15", "machine": "A", "unit": "seconds",
 "what": "出图方每个作业的 GPU 时间：30 步去噪 + fp32 VAE 解码，不含验证",
 "honest": {"0": 1.05, "1": 1.04, ...},
 "strategies": {"skip_even": {"0": 0.55, ...}, "distilled:nota-ai/bk-sdm-small": {...}}}
```

  `honest` 与各策略可以是"作业号 → 秒"的字典（按共同作业配对），也可以是等长列表（按顺序配对）。

### 4.2 E3 主档认证

- **复算单元**：标定集每个作业 4 条（A>B、B>A 交叉，A>A、B>B 同机）；测试集每个作业 2 条交叉。方向由 `producer`、`verifier` 的机器字母决定。
- **容差表** `tau_table.json`：

```json
{"schema": "vgen.tau_table/1", "model": "sd15", "tier": "R*", "c": 3.0, "T": 30,
 "M": [30 个数], "tau": [30 个数], "calib_jobs": [101, ..., 140], "sha256": "<摘要>"}
```

- **摘要的算法**（W2 写表时请直接调用 `analysis.cert_analysis.make_tau_table` 或 `tau_digest`）：取 `{"schema","model","tier","c","T","tau"}` 六个字段（`c`、`tau` 转成浮点数，`T` 为整数），用 `json.dumps(..., sort_keys=True, separators=(",", ":"), allow_nan=False)` 序列化，前面加字节串 `VGEN-tau|v1|`，求 SHA-256。
- 另外可以有旁挂文件 `tau_table.sha256`（内容为文件字节的 SHA-256，格式同 `sha256sum`）。
- 检查内容：内嵌摘要是否与表内容一致；旁挂摘要是否与文件字节一致；表里的 τ 是否与从标定单元重算的 3×M 一致（相对差 ≤ 1e-9）；`c` 是否为 3；测试单元的 `tau_sha256` 是否都指向这张表。任何一项不符，状态记为 `problem`，列出原因。
- **VAE 记录**（`"record": "vae"`）：`job`、`split`、`source`（解码的是哪台机器生成的潜变量）、`local_max`（8×8 块平均差的最大值，0–255 灰度级）、`max_abs`、`psnr`。
- **轨迹对比记录**（可选，`"record": "pair"`）：`job`、`split`、`rel_x`（31 个数：状态 0..30 上 A、B 两条轨迹的相对 L2 差）。用于"单步复算 vs 整图重跑"图；没有时退回用关卡 B9 的数据。

### 4.3 E2 / E2b

- E2：每个（生成配置、复算配置、作业）一个单元，6 × 6 × 作业数。
- E2b：每个（作弊、复算配置、作业）一个单元；`producer` 缺省为 `A_fp16`（关卡作弊轨迹在 A 机 R 配置下生成）。

### 4.4 E4 容差内引导

- 引导或对照轨迹：`mode`（`steer` / `random`）、`budget`（0.25 / 0.5 / 0.9）、`job`（源提示词编号）、`target_job`、`steps`（B 机按 R\* 复算的 30 步）、`metrics`：

```json
{"psnr_vs_honest": 28.1, "lpips_vs_honest": 0.11, "clip_src": 0.29, "clip_tgt": 0.23}
```

  `lpips_vs_honest` 云上没有 LPIPS 时写 `null`。`image` 为可选的 PNG 相对路径（相对单元文件所在目录或 `e4/sd15/`）。
- 诚实图：`mode` 为 `honest`，`job`、`target_job`、`metrics: {"clip_src", "clip_tgt"}`、可选 `image`。

## 5. 配置名

- 规范写法：`<机器>_<精度>`，机器为 `A` / `B`，精度为 `fp16` / `bf16` / `fp32`。固定顺序：`A_fp16, A_bf16, A_fp32, B_fp16, B_bf16, B_fp32`。
- 也接受：`A-float16`、`B/bfloat16`、`["A", "fp32"]`、`{"machine": "A", "dtype": "float16"}`；只写机器字母时按 fp16（主档 R\*）处理。
- 参考配置（三态裁决的复核方）是 `A_fp16`；主档 R\* 是 `A_fp16`、`B_fp16`。

## 6. 和 W2 对接的办法

- 字段别名表：`adapters.FIELD_ALIASES`（如 `prompt_no`→`job`，`gen_config`→`producer`，`recompute`→`verifier`，`strategy`→`cheat`）。
- 精度别名表：`adapters.DTYPE_ALIASES`；E4 模式别名：`adapters.MODE_ALIASES`；E2b 作弊名别名：`bond_region.E2B_ALIASES`。
- 目录名：`adapters.EXPERIMENT_DIRS`。
- `exp/gate_run.py` 的单元文件名原来直接用设置名（含 `/` 和 `:`），W2 已修（`docs/GATE_RUNNER_CHANGES.md` 第 1 条）。本分析本来就递归读取、按 JSON 的 `setting` 字段识别，新旧文件名都能读。

## 7. 分析口径（PREREG 没写死、由本代码定下的细节）

### 7.1 E3
- 误罚事件：任一交叉方向、任一步 `rel_eps > τ_s`（非有限值算超限）。
- 作业不完整（缺方向或缺步）：已出现超限的照样算误罚；没出现超限的记"未评估"，不进分母，另行列出。
- 上界：精确 Clopper–Pearson，单侧 95%（f_U）；同时给双侧 95% 区间。
- 标定集出现非有限值：τ 变成无穷大，整张表记为无效，下游（E2、E4、E7）不用它。

### 7.2 E2
- 比值：逐个格子算 `rel_eps / τ_s`，再取最大、99% 分位、中位数（线性插值，含无穷大时按无穷大处理）。
- 判决分裂率：同一条轨迹、同一步、两种复算配置一个 ≤ τ_s、一个 > τ_s 的格子数 ÷ 可比格子数；按复算配置两两列出，并给总数。
- bf16 结论里的"主档水平"取 R\* 两个交叉配对（A_fp16→B_fp16、B_fp16→A_fp16）作业接受率的较小者。
- SDXL 没有 E3 容差表：只报原始误差统计，不报比值、接受率、分裂率和检出率。

### 7.3 E4
- 翻转：诚实图 `clip_src > clip_tgt`，且引导后的图 `clip_tgt > clip_src`。主口径的分母是"诚实图更像源提示词"的作业数，另给全体作业为分母的版本。
- 相似度差值：`d_src`、`d_tgt`，以及 `d_margin = (tgt − src)_引导后 − (tgt − src)_诚实`；中位数配 bootstrap 区间（按作业重抽，百分位法）。
- 与随机方向对照：同一作业、同一预算配对，报 `d_margin` 之差的中位数和区间，以及两边的翻转数。

### 7.4 E7 保证金区间
- d_a：作业 j 在策略 a 下超过 τ_s 的步数，非有限值算可拒绝；缺失步不算（保守）。方向 A 用关卡单元（A 机复算），方向 B 用 E2b 里 `B_fp16` 的复算。
- **联合族**（PREREG 4.2，已写明）：{f_U} ∪ {每种策略、每个复算方向的 p_{a,L}} ∪ {每个省算力策略的 S_{a,U}}，K = 1 + 2 × 策略数 + 省算力策略数，族中每一项的水平都是 α/K，α = 0.05。改内容和假量化策略的 S_a 按定义为 0，不是统计量，不进族。
- p_a(k) = 1 − C(T−d_a, k)/C(T, k)；p_{a,L}(k) = 各作业 p_a(k) 的 **type-1 分位数**（经验分布函数的广义逆，不插值，严格低于它的作业少于该比例），水平 α/K；作业不超过 50 个时就是最小值。对现有的复算方向取较小者，族里仍按 2 个方向计数。
- S_a = 1 − C_a / C_job，C 取 E0 冒烟的每次 CFG 秒数 × 每个作业的调用次数（跳步 15 次，其余 30 次），除以诚实作业的同样乘积。这是单次测量，没有置信区间，所以 S_{a,U} = S_a，表格和输出里写明"single measurement, no CI"。分类表（`bond_region.STRATEGY_RULES`）：

| 策略 | 类别 | S_a |
|---|---|---|
| `skip_even` | 省算力 | 实测 |
| `distilled:*` | 省算力 | 实测 |
| `int8` | 假量化，不真正提速 | 0 |
| `S1`、`S2`（换模型） | 改内容 | 0 |
| `lcm_lora_*`、`synlora_*` | 改内容 | 0 |
| `prompt_swap`、`cfg_half` | 改内容 | 0 |
| 其他 | 未分类 | 不参与，单独列出 |

- f_U：用 E3 的（误罚数, 有效作业数）按 α/K 重新算 Clopper–Pearson 单侧上界，不直接用 E3 报告的 95% 上界。
- **主口径可行条件**（PREREG 4.2）：max_a [S_{a,U}/(q·p_{a,L} − q·f_U) − P]₊ ≤ B ≤ L_H/(q·f_U) − P，并要求每个 S_{a,U} > 0 的省算力策略 p_{a,L} > f_U。两边都乘 q：作业只有被审计才可能被抓，也只有被审计才可能被误罚。
- 附录敏感性（不是主口径）：早先草案用不乘 q 的 f_U，即 S_{a,U}/(q·p_{a,L} − f_U) − P ≤ B ≤ L_H/f_U − P，单独成表 `tab_bond_literal.tex`，标明"appendix sensitivity only"。
- 不可行的原因分四种：`p_le_f`（某个省算力策略 p_{a,L} ≤ f_U，多少保证金都没用）、`honest_loss_budget`（上界 < 0）、`empty_interval`（下界 > 上界）、`missing_input`（缺计时或缺作弊轨迹）。
- 改内容的策略：报告威慑外部收益 G 所需的倍数 m = 1/(q·p_{a,L}(k) − q·f_U)，即 B ≥ m·G − P；p_{a,L} ≤ f_U 时记为"多少保证金都不够"。
- 网格：k ∈ {1, 2, 4, 8}，q ∈ {0.01, 0.05, 0.1, 0.2, 1}，P ∈ {0, 1}，L_H ∈ {0.01, 0.1}（单位 C_job），共 80 格。

### 7.5 E7 委员会模拟
- 委员会是 6 种复算配置的可重复多重集合；同一配置复用同一个残差。对"均匀构成"直接按多项分布精确求期望，没有蒙特卡洛噪声。
- "最差构成"：在诚实轨迹上 `rel_eps/τ_s` 的 99% 分位数最大的那种配置（并列时比最大值、再比中位数）。
- 同一个委员会判同一个作业的所有被抽步。作业级比率给 k 步审计（k = 1, 2, 4, 8）和全步审计。
- 诚实轨迹默认只用 R\* 档的生成方（A_fp16、B_fp16）；全部 6 种生成方的结果作为敏感性分析另存。
- 期望复算次数（每个被抽步）：单人 1；中位数 m；三态 m + 灰区率。每个被审计作业（k 步）乘以 k。
- 灰区率给两种：逐步（被抽步落入灰区的比例）和作业级（k 个被抽步里至少一个落入灰区、要送参考复核的作业比例）。
- 论文 E7 段落用的口径（`paper/sections/06_evaluation.tex`）：最差构成、m = 5、三态、k = 4 步审计；误罚、灰区、漏判都按作业级算，期望复算次数 = 4 ×（5 + 逐步灰区率）。
- 区间：先在作业内对轨迹求平均，再按作业 bootstrap。

## 8. 输出

### 8.1 表格（`paper/generated/`）

- **每个文件是一个"裸" tabular**（booktabs），不含 `table` 环境和标题：论文用 `\vgGenTable{名字}{...}` 读入，外面套自己的 `table` 环境和标题（`paper/main.tex` 的约定）。
- 文件开头的注释里写了建议的标题、标签和字号（如 `\scriptsize`）；宽表必须用建议字号或更小。
- 合成数据时，表格第一行是跨全部列的"[FIXTURE -- synthetic data, not results]"。
- 论文目前直接读入的是 `tab_gate`、`tab_guidance`；其余用于正文或附录，由 W5 决定。

| 文件 | 内容 |
|---|---|
| `tab_gate.tex` | 每个模型一行：良性最大（设置）、换模型最小（设置）、分离比、良性设置里最低的整图 PSNR 中位数（设置）、逐步口径（判定数字取自 `gate_run.analyze()`） |
| `tab_gate_settings_sd15.tex`、`tab_gate_settings_sdxl.tex` | 关卡各设置的单步误差和整图重跑偏差（描述性） |
| `tab_cert.tex` | E3 误罚数、f̂、f_U、区间、分方向、c = 2、VAE、容差表摘要和检查状态 |
| `tab_tau.tex` | τ_s 与 M_s 三栏表 |
| `tab_matrix_sd15.tex`、`tab_matrix_sdxl.tex` | 6 × 6 接受矩阵（SDXL 为 p99 误差矩阵） |
| `tab_matrix_stats_sd15.tex`、`tab_matrix_stats_sdxl.tex` | 36 个配对的完整统计（附录用） |
| `tab_split.tex` | 判决分裂率（复算配置两两） |
| `tab_e2b.tex` | 各作弊在各复算配置下的逐步检出率 |
| `tab_guidance.tex` | E4 接受率、PSNR、LPIPS、相似度差、翻转，及与随机对照的配对比较 |
| `tab_savings.tex` | 各策略的类别与 S_a、S_{a,U} |
| `tab_detect.tex` | d_a 与 p_{a,L}(k) |
| `tab_bond.tex` | 80 格可行区间，主口径 S_U/(q·p_L − q·f_U) − P ≤ B ≤ L_H/(q·f_U) − P |
| `tab_bond_literal.tex` | 附录敏感性：不乘 q 的 f_U（早先草案），不是主口径 |
| `tab_cost.tex` | E5（正文）：8 条 k = 4 路径（含"not revealed"：出图方不揭示、被罚）的结局、gas（含提款）、blob 数（SD1.5、SDXL）、区块数；`\scriptsize` 下高不超过 2.9 cm（W5 要求，测试里用 LaTeX 实测）；标题注释里写明被审计路径的 gas 随抽中的步变化（附 W1 重复运行的数） |
| `tab_cost_prices.tex` | E5（附录）：价格网格（3 档执行 gas 价 × 3 档 blob 费）下 q = 0.05 的每图成本（毫 ETH），N = 1、100、1000；blob 费低于 EIP-7918 下限的价格标 \*（主网上不会出现，只作对照，沿用 W1 的标记）；N = 100、1000 标 † 为"下界推算"（合约没有实现批量承诺） |
| `tab_cost_batch.tex` | E5：10 gwei / 1 gwei 时，每图成本随 N 和 q 的变化（附录）；N = 100、1000 另列"每张图另写凭证"的下界推算 |
| `tab_bond_content.tex` | 改内容策略的威慑倍数 |
| `tab_committee.tex`、`tab_committee_miss.tex` | 委员会：诚实误罚、灰区、复算次数；各作弊漏判 |

- 论文导言区需要 `\usepackage{booktabs}` 和 `\usepackage{amsmath}`（`tab_detect.tex` 用 `\binom`）。
- 数据缺失的部分仍会生成同名文件，内容是一行"not evaluated: 原因"，保证论文能编译。
- E5 的数据来自 W1 的 `results/chain/costs.json`；本程序只负责排版，数字原样取用。

### 8.2 图（`paper/figs/generated/`，PDF，色盲友好配色：分类色取验证过的蓝、橙、青三色，数值用单色蓝阶）

| 文件 | 宽度 | 内容 |
|---|---|---|
| `fig_gate_residuals.pdf` | 全宽（≤ 12.2 cm） | 关卡逐步：良性最大、换模型最小、10 倍良性最大线；SD1.5、SDXL 两栏（论文 `fig:gate`） |
| `fig_precision_matrix.pdf` | 半宽（≤ 6.2 cm） | SD1.5 的 6 × 6 接受矩阵（论文 `fig:matrix` a） |
| `fig_feasibility_map.pdf` | 半宽（≤ 6.2 cm），高约 4.8 cm | 保证金可行区域，4 个 (P, L_H) 小图，坐标轴只标 $k$、$q$（论文 `fig:matrix` b） |
| `fig_single_vs_rerun.pdf` | 全宽 | 单步复算误差 vs 整图重跑的逐状态差距 |
| `fig_acceptance_matrix.pdf` | 全宽 | SD1.5 接受矩阵 + SDXL 的 p99 误差矩阵 |
| `fig_bond_region.pdf` | 全宽 | 保证金可行区域（大图，附录用） |
| `fig_committee.pdf` | 全宽 | 委员会：诚实误罚、灰区率、最难抓的作弊的漏判率，随 m 变化 |
| `fig_steer_examples.pdf` | 全宽 | 引导示例图（需要 E4 图像） |
| `fig_steer_summary.pdf` | 全宽 | 引导效果随预算 b 的变化，与随机方向对照 |

- 论文 `fig:gate` 的标题里写了"and other cheats"，但图里没有画"其他作弊的最小值"：跳步作弊没被跳的步与诚实步完全相同（误差约 1e-8），取最小值没有意义。请 W5 改标题，或指定要画哪几种作弊。

### 8.3 数字宏（`paper/generated/numbers.tex`）

- 全部以 `\vg` 开头，只含字母（LaTeX 命令名不能有数字：SD1.5 写作 `SDOneFive`，k = 4 写作 `KFour`，b = 0.9 写作 `BNinety`，m = 7 写作 `MSeven`）。
- 每个宏都会定义；没有数据时值为 `n/a`。
- 合成数据时，每个宏的值都包在 `\vgFixtureMark{...}` 里，排出来带上标"[FIXTURE]"；`\vgDataStatus` 为 `FIXTURE`。真实数据时 `\vgDataStatus` 为 `RESULTS`，`\vgFixtureMark` 不加任何标记。
- 百分数宏的值带 `\%`；科学计数的值用 `\ensuremath`，正文和公式里都能用。
- 论文（W5）在 `paper/numbers_placeholder.tex` 里用 `\providecommand` 给自己用到的宏留了"[TBD]"占位，并且先读 `generated/numbers.tex`。所以下面"论文用名"一表里的宏由本程序定义后，占位自动失效。两套名字并存：W4 原名用于附录和自查，论文用名与正文一一对应。
- E6 和装机信息类的宏（`\vgNumTests`、`\vgGPUB` 等）不归 W4，本程序不定义。E5 的几个宏按 W1 的 `results/chain/costs.json` 定义，`\vgDemoOutcome` 按 W1 的 `results/e2e/e2e_results.json` 定义（`\vgDemoBlocks`、`\vgDemoGas` 仍由 W5/W1 决定）。
- **E5、E8 是真实的 CPU 结果**（本地链），任何模式下都读项目里 W1 的真实文件（`run_all.py --chain-costs` 可改路径），合成数据模式下也不加 FIXTURE 标记；`numbers.tex` 开头的注释列出这些例外。

**论文用名**（取值与下面的原名表一致的，直接复用同一个数）：

| 宏 | 含义 |
|---|---|
| `\vgSepRatioSD` | GATE separation ratio, SD1.5 |
| `\vgSepRatioXL` | GATE separation ratio, SDXL |
| `\vgSepRatioMin` | smaller of the two GATE separation ratios |
| `\vgBenignMaxSD` | GATE max benign rel_eps, SD1.5 |
| `\vgBenignMaxXL` | GATE max benign rel_eps, SDXL |
| `\vgSubMinSD` | GATE min substitution (model swap) rel_eps, SD1.5 |
| `\vgSubMinXL` | GATE min substitution rel_eps, SDXL |
| `\vgPSNRMinMedian` | lowest median full-rerun PSNR over benign settings and models (dB) |
| `\vgPSNRMinSetting` | model and benign setting attaining it, e.g. SDXL, B9 |
| `\vgPerStepRule` | per-step criterion (GATE 5), holds / fails per model |
| `\vgMatrixAccFp` | E2 min job acceptance over producer-verifier pairs without bf16 (percent), SD1.5 |
| `\vgMatrixAccBf` | E2 min job acceptance over pairs involving bf16 (percent), SD1.5 |
| `\vgBfVerdict` | bf16 tier supported / not supported (PREREG 2 rule), SD1.5 |
| `\vgSplitRateMax` | E2 max pairwise verdict-split rate between two verifier configurations (percent) |
| `\vgCheatDetectMin` | E2b min step detection rate over cheats x verifier configurations (percent) |
| `\vgFalseSlashCount` | E3 false slashes among the test jobs |
| `\vgSameMachineMax` | same-machine recomputation noise floor (max rel_eps) |
| `\vgImgExceed` | E3 image-check exceedance rate on the test jobs (percent) |
| `\vgGuideAccept` | E4 full-step acceptance of steered trajectories, b = 0.9 (percent) |
| `\vgGuidePSNR` | E4 median PSNR steered vs honest image, b = 0.9 (dB) |
| `\vgGuideLPIPS` | E4 median LPIPS steered vs honest image, b = 0.9 |
| `\vgGuideFlip` | E4 preference-flip rate (eligible jobs), steered, b = 0.9 (percent) |
| `\vgGuideFlipRand` | E4 preference-flip rate (eligible jobs), random direction, b = 0.9 (percent) |
| `\vgFeasibleCells` | feasible grid points, 'x of y' (PREREG formula) |
| `\vgMinBond` | smallest feasible bond at k = 4, q = 0.05, P = 1, L_H = 0.1, with unit C_job, or infeasible (reason) |
| `\vgCommitteeFS` | honest job false slash, m = 5, worst composition, three-state, k = 4 audit (percent) |
| `\vgGreyRate` | honest jobs sent to the reference (any of k = 4 steps grey), m = 5, worst, three-state (percent) |
| `\vgCommitteeMiss` | max job miss rate over E2b cheats, m = 5, worst, three-state, k = 4 audit (percent) |
| `\vgExpRecomp` | expected single-step recomputations per audited job, k = 4, m = 5, worst, three-state |
| `\vgGasUnaudited` | E5 execution gas of the unaudited path (normal), SD1.5 |
| `\vgGasAudited` | E5 execution gas of the audited path at k = 4 (challenged), SD1.5, excl. blob gas |
| `\vgGasAppeal` | E5 execution gas of the grey-zone appeal path (grey), SD1.5 |
| `\vgBlobsSD` | E5 blobs per k = 4 audit, SD1.5 |
| `\vgBlobsXL` | E5 blobs per k = 4 audit, SDXL |
| `\vgCostPerImage` | E5 ETH per image, N = 1000, q = 0.05, 10 gwei, 1 gwei blob fee, SD1.5 (lower-bound projection) |
| `\vgCostPerImageSingle` | E5 ETH per image, N = 1 (measured), q = 0.05, 10 gwei, 1 gwei blob fee, SD1.5 |
| `\vgCostPerImageAttest` | E5 ETH per image as vgCostPerImage plus a per-image attestation write (lower-bound projection) |
| `\vgDemoOutcome` | E8 outcome of each end-to-end job (honest, skip-step cheat, grey zone, low-resolution cheat) |

**W4 原名**：

| 宏 | 含义 |
|---|---|
| `\vgDataStatus` | FIXTURE or RESULTS |
| `\vgGateVerdict` | GATE verdict: pass / partial pass / fail / incomplete |
| `\vgGateCondTwo` | GATE condition 2 (some benign setting has full-rerun median PSNR < 30 dB): holds / does not hold |
| `\vgSepRatioSDOneFive` | GATE separation ratio, SD1.5 |
| `\vgSepRatioSDXL` | GATE separation ratio, SDXL |
| `\vgBenignMaxSDOneFive` | GATE max benign single-step rel_eps, SD1.5 |
| `\vgBenignMaxSDXL` | GATE max benign single-step rel_eps, SDXL |
| `\vgSwapMinSDOneFive` | GATE min model-swap single-step rel_eps, SD1.5 |
| `\vgSwapMinSDXL` | GATE min model-swap single-step rel_eps, SDXL |
| `\vgPerStepOkSDOneFive` | GATE per-step criterion holds (yes/no), SD1.5 |
| `\vgPerStepOkSDXL` | GATE per-step criterion holds (yes/no), SDXL |
| `\vgCertNCalib` | E3 calibration jobs used |
| `\vgCertNTest` | E3 test jobs evaluated |
| `\vgCertNMissing` | E3 test jobs not evaluated (missing or incomplete) |
| `\vgCertFailures` | E3 false slashes (c = 3) |
| `\vgFHat` | E3 false-slash rate (percent) |
| `\vgFUpper` | E3 one-sided 95% Clopper-Pearson upper bound f_U (percent) |
| `\vgFUpperRaw` | f_U as a decimal |
| `\vgFCILow` | E3 two-sided 95% interval, lower end (percent) |
| `\vgFCIHigh` | E3 two-sided 95% interval, upper end (percent) |
| `\vgCertFailuresAB` | E3 jobs failing in direction A>B |
| `\vgCertFailuresBA` | E3 jobs failing in direction B>A |
| `\vgTauC` | preregistered tolerance factor c |
| `\vgTauCSens` | sensitivity tolerance factor |
| `\vgCertFailuresCTwo` | E3 false slashes with c = 2 (report only) |
| `\vgFUpperCTwo` | f_U with c = 2 (percent) |
| `\vgTauMin` | smallest tau_s |
| `\vgTauMax` | largest tau_s |
| `\vgTauDigest` | tau table digest (first 16 hex digits) |
| `\vgTauCheck` | tau table hash check: ok / problem / missing |
| `\vgSelfNoiseMax` | same-machine re-run noise floor (max rel_eps, calibration) |
| `\vgCertMaxRatio` | max rel_eps / tau_s over the E3 test set (finite values) |
| `\vgTauImg` | E3 image tolerance tau_img (8x8 patch mean abs diff, 0-255 levels) |
| `\vgVaeExceed` | E3 test jobs exceeding tau_img |
| `\vgVaeExceedRate` | E3 decode exceedance rate (percent) |
| `\vgVaeUpper` | one-sided 95% upper bound of the decode exceedance rate (percent) |
| `\vgMatrixJobsSDOneFive` | E2 jobs, SD1.5 |
| `\vgMatrixJobsSDXL` | E2 jobs, SDXL |
| `\vgAccRstarCrossSDOneFive` | E2 min job acceptance of the R* cross-machine pairs (percent), SD1.5 |
| `\vgAccBfSixteenMinSDOneFive` | E2 min job acceptance over pairs involving bf16 (percent), SD1.5 |
| `\vgBfSixteenSupportedSDOneFive` | bf16 tier supports the detection guarantee (yes/no), SD1.5 |
| `\vgSplitRateSDOneFive` | E2 pairwise verdict-split rate over all verifier pairs (percent), SD1.5 |
| `\vgSplitRateRstarSDOneFive` | E2 verdict-split rate between the two R* verifiers (percent), SD1.5 |
| `\vgMaxRatioRstarCrossSDOneFive` | E2 max rel_eps / tau_s over the R* cross pairs, SD1.5 |
| `\vgPNinetyNineRstarCrossSDXL` | E2 p99 rel_eps of the SDXL fp16 cross-machine pairs (no tau table) |
| `\vgEtwobDetSOne` | E2b min over verifier configs of the step detection rate, model swap S1 (percent) |
| `\vgEtwobDetLcm` | E2b min step detection rate, LCM-LoRA 0.5 (percent) |
| `\vgEtwobDetIntEight` | E2b min step detection rate, int8 (percent) |
| `\vgEtwobDetSkip` | E2b min step detection rate, skip-even (percent) |
| `\vgSteerJobs` | E4 jobs |
| `\vgSteerEligible` | E4 jobs whose honest image prefers the source prompt |
| `\vgSteerAccBTwentyFive` | E4 full-step acceptance, steer arm, b = 0.25 (percent) |
| `\vgSteerAccBFifty` | E4 full-step acceptance, steer arm, b = 0.5 (percent) |
| `\vgSteerAccBNinety` | E4 full-step acceptance, steer arm, b = 0.9 (percent) |
| `\vgRandAccBTwentyFive` | E4 full-step acceptance, rand arm, b = 0.25 (percent) |
| `\vgRandAccBFifty` | E4 full-step acceptance, rand arm, b = 0.5 (percent) |
| `\vgRandAccBNinety` | E4 full-step acceptance, rand arm, b = 0.9 (percent) |
| `\vgSteerFlipBTwentyFive` | E4 preference-flip rate among eligible jobs, steer arm, b = 0.25 (percent) |
| `\vgSteerFlipBFifty` | E4 preference-flip rate among eligible jobs, steer arm, b = 0.5 (percent) |
| `\vgSteerFlipBNinety` | E4 preference-flip rate among eligible jobs, steer arm, b = 0.9 (percent) |
| `\vgRandFlipBTwentyFive` | E4 preference-flip rate among eligible jobs, rand arm, b = 0.25 (percent) |
| `\vgRandFlipBFifty` | E4 preference-flip rate among eligible jobs, rand arm, b = 0.5 (percent) |
| `\vgRandFlipBNinety` | E4 preference-flip rate among eligible jobs, rand arm, b = 0.9 (percent) |
| `\vgSteerPsnrBTwentyFive` | E4 median PSNR vs honest image, steer arm, b = 0.25 (dB) |
| `\vgSteerPsnrBFifty` | E4 median PSNR vs honest image, steer arm, b = 0.5 (dB) |
| `\vgSteerPsnrBNinety` | E4 median PSNR vs honest image, steer arm, b = 0.9 (dB) |
| `\vgSteerMarginBTwentyFive` | E4 median CLIP margin change, steer arm, b = 0.25 |
| `\vgSteerMarginBFifty` | E4 median CLIP margin change, steer arm, b = 0.5 |
| `\vgSteerMarginBNinety` | E4 median CLIP margin change, steer arm, b = 0.9 |
| `\vgSteerMarginLoBTwentyFive` | E4 bootstrap 95% CI low, margin change, b = 0.25 |
| `\vgSteerMarginLoBFifty` | E4 bootstrap 95% CI low, margin change, b = 0.5 |
| `\vgSteerMarginLoBNinety` | E4 bootstrap 95% CI low, margin change, b = 0.9 |
| `\vgSteerMarginHiBTwentyFive` | E4 bootstrap 95% CI high, margin change, b = 0.25 |
| `\vgSteerMarginHiBFifty` | E4 bootstrap 95% CI high, margin change, b = 0.5 |
| `\vgSteerMarginHiBNinety` | E4 bootstrap 95% CI high, margin change, b = 0.9 |
| `\vgSteerMinusRandMarginBNinety` | E4 median paired margin difference steer - random, b = 0.9 |
| `\vgBondFamilySize` | joint Bonferroni family size K = 1 (f_U) + 2 x strategies (p_L) + compute-saving strategies (S_U) |
| `\vgBondLevelEach` | per-statement level alpha / K |
| `\vgBondFUpper` | f_U used in the bond formula, recomputed at alpha / K (percent) |
| `\vgBondFeasibleCells` | feasible grid cells (PREREG formula) |
| `\vgBondTotalCells` | grid cells |
| `\vgBondFeasPZeroLHOne` | feasible (k, q) cells out of 20 at P = 0, L_H = 0.01 |
| `\vgBondFeasPZeroLHTen` | feasible (k, q) cells out of 20 at P = 0, L_H = 0.1 |
| `\vgBondFeasPOneLHOne` | feasible (k, q) cells out of 20 at P = 1, L_H = 0.01 |
| `\vgBondFeasPOneLHTen` | feasible (k, q) cells out of 20 at P = 1, L_H = 0.1 |
| `\vgBondMin` | smallest feasible bond over the grid (C_job) or infeasible |
| `\vgBondMinCell` | grid cell of the smallest feasible bond |
| `\vgBondLiteralFeasibleCells` | feasible cells with the unscaled-f_U draft formula (appendix sensitivity only) |
| `\vgSaveSkip` | net saving S_a of skip-even (percent of C_job) |
| `\vgSaveSkipUpper` | upper bound S_{a,U} of skip-even (percent) |
| `\vgSaveDistilled` | net saving of the distilled model (percent) |
| `\vgSaveDistilledUpper` | upper bound S_{a,U} of the distilled model (percent) |
| `\vgPLowSkipKOne` | p_L(k = 1) of skip-even |
| `\vgPLowSkipKTwo` | p_L(k = 2) of skip-even |
| `\vgPLowSkipKFour` | p_L(k = 4) of skip-even |
| `\vgPLowSkipKEight` | p_L(k = 8) of skip-even |
| `\vgPLowIntEightKOne` | p_L(k = 1) of int8 |
| `\vgPLowIntEightKTwo` | p_L(k = 2) of int8 |
| `\vgPLowIntEightKFour` | p_L(k = 4) of int8 |
| `\vgPLowIntEightKEight` | p_L(k = 8) of int8 |
| `\vgContentMultSOneKFour` | bond multiplier 1/(p_eff - f_U) for model swap S1 at q = 1, k = 4 |
| `\vgContentUndeterrable` | content/no-saving strategies with no deterring bond even at q = 1, k = 8 |
| `\vgContentUndeterrableList` | their names |
| `\vgCommWorst` | worst (largest-error) verifier configuration |
| `\vgCommFSUniformMedianMOne` | committee honest job-level false slash (full audit), uniform, Median, m = 1 (percent) |
| `\vgCommFSUniformMedianMThree` | committee honest job-level false slash (full audit), uniform, Median, m = 3 (percent) |
| `\vgCommFSUniformMedianMFive` | committee honest job-level false slash (full audit), uniform, Median, m = 5 (percent) |
| `\vgCommFSUniformMedianMSeven` | committee honest job-level false slash (full audit), uniform, Median, m = 7 (percent) |
| `\vgCommFSUniformThreeStateMOne` | committee honest job-level false slash (full audit), uniform, ThreeState, m = 1 (percent) |
| `\vgCommFSUniformThreeStateMThree` | committee honest job-level false slash (full audit), uniform, ThreeState, m = 3 (percent) |
| `\vgCommFSUniformThreeStateMFive` | committee honest job-level false slash (full audit), uniform, ThreeState, m = 5 (percent) |
| `\vgCommFSUniformThreeStateMSeven` | committee honest job-level false slash (full audit), uniform, ThreeState, m = 7 (percent) |
| `\vgCommFSWorstMedianMOne` | committee honest job-level false slash (full audit), worst, Median, m = 1 (percent) |
| `\vgCommFSWorstMedianMThree` | committee honest job-level false slash (full audit), worst, Median, m = 3 (percent) |
| `\vgCommFSWorstMedianMFive` | committee honest job-level false slash (full audit), worst, Median, m = 5 (percent) |
| `\vgCommFSWorstMedianMSeven` | committee honest job-level false slash (full audit), worst, Median, m = 7 (percent) |
| `\vgCommFSWorstThreeStateMOne` | committee honest job-level false slash (full audit), worst, ThreeState, m = 1 (percent) |
| `\vgCommFSWorstThreeStateMThree` | committee honest job-level false slash (full audit), worst, ThreeState, m = 3 (percent) |
| `\vgCommFSWorstThreeStateMFive` | committee honest job-level false slash (full audit), worst, ThreeState, m = 5 (percent) |
| `\vgCommFSWorstThreeStateMSeven` | committee honest job-level false slash (full audit), worst, ThreeState, m = 7 (percent) |
| `\vgCommGreyUniformMOne` | three-state grey-zone rate on honest steps, uniform, m = 1 (percent) |
| `\vgCommGreyUniformMThree` | three-state grey-zone rate on honest steps, uniform, m = 3 (percent) |
| `\vgCommGreyUniformMFive` | three-state grey-zone rate on honest steps, uniform, m = 5 (percent) |
| `\vgCommGreyUniformMSeven` | three-state grey-zone rate on honest steps, uniform, m = 7 (percent) |
| `\vgCommRecompUniformMOne` | expected recomputations per audited step, three-state, uniform, m = 1 |
| `\vgCommRecompUniformMThree` | expected recomputations per audited step, three-state, uniform, m = 3 |
| `\vgCommRecompUniformMFive` | expected recomputations per audited step, three-state, uniform, m = 5 |
| `\vgCommRecompUniformMSeven` | expected recomputations per audited step, three-state, uniform, m = 7 |
| `\vgCommMissIntEightMedianMOne` | step-level miss rate of int8, uniform, Median, m = 1 (percent) |
| `\vgCommMissIntEightMedianMThree` | step-level miss rate of int8, uniform, Median, m = 3 (percent) |
| `\vgCommMissIntEightMedianMFive` | step-level miss rate of int8, uniform, Median, m = 5 (percent) |
| `\vgCommMissIntEightMedianMSeven` | step-level miss rate of int8, uniform, Median, m = 7 (percent) |
| `\vgCommMissIntEightThreeStateMOne` | step-level miss rate of int8, uniform, ThreeState, m = 1 (percent) |
| `\vgCommMissIntEightThreeStateMThree` | step-level miss rate of int8, uniform, ThreeState, m = 3 (percent) |
| `\vgCommMissIntEightThreeStateMFive` | step-level miss rate of int8, uniform, ThreeState, m = 5 (percent) |
| `\vgCommMissIntEightThreeStateMSeven` | step-level miss rate of int8, uniform, ThreeState, m = 7 (percent) |

## 9. 合成数据（`tests/fixtures/analysis/`）

- 由 `analysis/fixtures.py` 按固定种子生成，目录形状与第 2 节相同，根目录的 `MANIFEST.json` 写明 `"fixture": true`。
- 数值大致参照 CPU 试点（`results/pilot/smoke`）的量级，**全部是编造的**；故意放进去一次误罚（作业 287，B>A，第 27 步）、一次只在 c = 2 下超限的情况（作业 333）、一次 VAE 超限（作业 199）、若干缺失的 LPIPS，用来检验各种分支。另有 W2 格式的 E0 冒烟计时 `smoke/A/timing.json`，同样是编造的。E5、E8 不用合成数据，始终读 W1 的真实结果。
- 用合成数据生成的表、宏、图都带"FIXTURE"标记，不能当结果引用。

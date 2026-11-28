# DiffSettle 链上层设计与实测（W1）

写于 2026-11-21，按独立审查意见修订（第二版）。对应工作线 W1：合约、blob 证据、三态裁决、测试（E6）、成本（E5）、端到端演示（E8）。

> 标注约定：**[实测]** 是本仓库里实际跑出来的数字，写明出处；**[推算]** 是按假设算的；**[设计]** 只写设计、没有实现。

---

## 1. 一句话

`contracts/src/DiffSettle.sol` 把一张图的外包生成变成一个有期限的链上作业：请求方托管货款，并登记证据的格式（状态和图像的形状、精度、blob 数）；出图方押保证金并承诺整条轨迹；有人挑战后，抽步用的随机数取自挑战之后的区块；被抽中的状态必须以 EIP-4844 blob 发布，合约用 BLOBHASH 核对；验证方报告误差，按容差档分成通过、灰区、不通过三种；灰区和上诉交给参考仲裁复核一次；所有钱都记成待提取余额，由收款方自己提款；最后按 (图像摘要, 出图方) 写一条只升不降的凭证。

试点合约 `contracts/src/SpotCheck.sol` 原样保留，作为 v1 基线（`results/gas.md` 的数字来自它）。

## 2. 架构

| 层 | 组件 | 文件 |
|---|---|---|
| 链上合约 | 任务与托管、承诺与挑战、抽步揭示、blob 证据、三态裁决、结算与凭证（一个合约，运行时字节码 18,457 字节，上限 24,576） | `contracts/src/DiffSettle.sol` |
| 协议规范（Python） | 叶子 v2、容差档编号、必交叶子、检查编号、残差取整、三态规则、坏对象该报哪一项 | `vgen/spec.py`（只追加，原有函数不变） |
| | blob 编码与严格解码、KZG 承诺与 versioned hash、按 6 个 blob 一笔拆分交付 | `vgen/blob.py` |
| | 承诺 v2；作业描述决定的证据格式（`job_layout`）；按作业格式解码证据 | `vgen/trace.py`（只追加） |
| 链下运行时 | 出图方、验证方、参考仲裁（复用 `vgen/engine.py` 的生成和单步检查） | `tools/e2e_demo.py` |
| 工具 | 本地链、部署、普通交易与 blob 交易、读 blob | `tools/chain_bench.py`（`Chain` 类，演示也用它） |
| 测试工具 | 植入缺陷、看测试能否抓到 | `contracts/script/mutation_check.py` |
| 数据层 | 本地 anvil 节点保存 blob；验证方用 `anvil_getBlobByHash` 按 versioned hash 下载 | — |

**KZG 怎么算**：优先用 `ckzg`（本项目没装，这条路径写了但没测过）；实际用 Foundry 后备路径：把一个对象的载荷交给 `cast mktx --blob --eip4844 --path`，用一次性私钥离线签一笔不会发送的交易，再用 `cast decode-transaction` 取出 blob、承诺和证明。每次都核对 Foundry 造出的 blob 与 `vgen.blob` 的编码逐字节相同 **[实测]**。

**发 blob 交易**：每个 blob 的 KZG 证明只和它自己有关，所以几个对象的 sidecar 可以拼进同一笔交易。脚本用 anvil 的解锁开发账户发 `eth_sendTransaction`（不经手私钥）；anvil 验证每个 KZG 证明（篡改一个字节会被拒，报 `invalid KZG proof`），并由承诺推出 versioned hash **[实测]**。

## 3. 作业状态机

| 阶段 | 进入方式 | 可以做的事 | 期限 | 期限后的出口（任何人可调用） |
|---|---|---|---|---|
| Posted | 请求方 `postJob`：付货款 P + 仲裁费预算 F，登记作业摘要、容差档、T、k，以及证据格式（状态描述哈希、图像描述哈希、各自的 blob 数） | 出图方 `accept`；请求方随时 `cancel` | acceptWindow | `timeout` → 全额退给请求方（CANCELLED） |
| Accepted | 出图方 `accept`，押保证金 B ≥ minProverBond | 出图方 `commit`（根、图像摘要、0 号叶子证明） | commitWindow | `timeout` → 罚没（没有索赔方，保证金进公共池），货款退请求方 |
| Committed | `commit` | 任何人 `challenge`（押金 C） | challengeWindow | `finalize` → UNAUDITED_SETTLED |
| Challenged | `challenge` | 任何人 `reveal`：挑战区块之后第 3 个区块起，用 blockhash(挑战区块 + 2) 按 `challengeSteps` 抽 k 步 | revealWindow（< 254，保证 blockhash 可读） | `timeout` → 罚没，挑战者是索赔方 |
| Revealed | `reveal` | 任何人 `deliver`（可分多笔，每笔 ≤ 6 个 blob） | responseWindow（从揭示算起） | `timeout` → 罚没，挑战者是索赔方 |
| Responded | 全部必交对象到齐 | 验证方 `report`：通过（不押钱，不改状态）、灰区或不通过（押金 D） | disputeWindow | `finalize` → AUDIT_PASSED |
| FailClaimed | 残差 ≥ τ_fail | 出图方 `appeal` | appealWindow | `timeout` → 罚没，报告人是索赔方 |
| Escalated | 灰区报告自动升级，或出图方上诉 | 参考仲裁 `arbitrate`（复核全部被抽查项） | arbiterWindow | `timeout` → VOIDED（全部退回，见第 5 节） |
| Closed | 任一结算 | 只能提款 | — | — |

- 每个作业只有一个挑战位、一个争议位、一次升级。
- **为什么挑战之后才抽步**：如果抽步用的是承诺后的固定区块，抽中哪些步在挑战之前就公开了，出图方的关联地址可以只在"没抽中作弊步"时去挑战，拿到 AUDIT_PASSED。现在挑战时随机数所在的区块还不存在。
- **为什么没人揭示也罚出图方**：揭示任何人都能做，包括出图方自己；揭示是应答的一部分。如果没人揭示也不罚，作弊者的关联地址可以先挑战、看到抽签结果不利就不揭示，让作业变成"没审计"。所以诚实出图方要在揭示窗口内保持在线（第 12 节）。

## 4. 证据：叶子 v2 与 blob

### 4.1 叶子

共 T + 3 片叶子，位置和 v1 相同：0 号是作业描述摘要；1 + i 号是状态 i（状态 0 是 x_T，状态 T 是最终潜变量）；T + 2 号是图像。状态和图像的叶子为：

```
leaf = sha256("VGEN-v2|leaf" ‖ u32 叶子号 ‖ 描述哈希 ‖ 内容摘要 ‖ u64 字节数 ‖ u32 blob 数 ‖ 各 blob 的 versioned hash)
```

- 描述哈希 = sha256("VGEN-v2|desc|种类|精度|形状|simple31-v1")，绑定形状、精度和编码。
- 内容摘要 = v1 的张量摘要（`latent_digest` / `image_digest`）。图像叶子的内容摘要必须等于 `commit` 时申报的图像摘要，否则交付被拒（`ImageMismatch`）。
- Merkle 树、前缀、补零、`challengeSteps` 的输出都和 v1 逐字节相同（Golden 向量测试；另有模糊测试把新实现和 v1 合约的输出逐一比对）。

### 4.2 证据格式由作业描述决定（审查意见 H1）

只核对"叶子和根一致"不够：出图方可以按更低的分辨率生成一条更便宜、但前后一致的轨迹，验证方按交付的数组形状去复算，就发现不了。现在两层都绑定作业描述：

- **链上**：`postJob` 登记状态描述哈希、图像描述哈希和各自的 blob 数（由 `vgen.trace.job_layout` 从作业描述算出：状态是 float32 的 `job.shape`，图像是 uint8 的 `job.image_shape`，默认 (8h, 8w, 3)）。交付时描述哈希或 blob 数不对，合约拒收（`BadDescriptor` / `BadChunk`），出图方交不出证据，期满被罚。单个对象超过 64 个 blob 的作业在发布时就被拒。
- **链下**：验证方和仲裁先核对作业描述的摘要等于链上的作业摘要，再要求每个对象的描述、blob 数、解码出的形状都符合作业格式。

测试：合约 `testLowResolutionTrajectoryRejected`（作业 1×4×64×64，交付 1×4×32×32）；Python `test_low_resolution_trajectory_is_rejected_by_the_verifier`（作业 1×4×8×8，交付 1×4×4×4）；端到端演示的第四个作业（第 11 节）。

### 4.3 blob 编码（`vgen/blob.py`）

- 载荷 = 头部（`VGB2`、种类、精度、维数、叶子号、各维长度、字节数、内容摘要）+ 张量原始字节（C 顺序、小端）。
- 写成 32 字节的域元素：第 0 个 = 0x00 ‖ u64 载荷长度 ‖ 23 个 0；之后每个 = 0x00 ‖ 31 字节载荷。每个域元素首字节为 0，数值 < 2^248，小于 BLS12-381 的模数。每 4096 个域元素一个 blob，最后一个补零。
- 这正是 alloy `SimpleCoder` 的布局，所以 Foundry 能造出同样的 blob。解码是严格的：首字节非零、长度不符、补零区有非零字节、内容摘要不符，都拒绝；各维长度的乘积用 Python 整数算（`math.prod`），不会溢出成一个看似合理的长度。
- 每个对象需要的 blob 数 **[实测：tests/test_blob.py]**：

| 对象 | 字节数 | blob 数 |
|---|---|---|
| SD1.5 潜变量 1×4×64×64（float32） | 65,536 | 1 |
| SDXL 潜变量 1×4×128×128 | 262,144 | 3 |
| SD1.5 图像 512×512×3（uint8） | 786,432 | 7 |
| SDXL 图像 1024×1024×3 | 3,145,728 | 25 |
| 演示用 128 px：潜变量 1×4×16×16 / 图像 128×128×3 | 4,096 / 49,152 | 1 / 1 |

### 4.4 交付

- 必交对象：每个被抽中的步 s 的状态 s−1 和 s，加上 x_T、最终潜变量、图像（去重）。
- 每笔交易 ≤ 6 个 blob（EIP-7594 的单笔上限）。`vgen.blob.plan_delivery` 把每笔填满；放不下的对象拆成几段，合约按对象记录已到的 blob（`partialMask`），全部到齐才算交付完。
- 每一项带上叶子的全部字段和 Merkle 证明，并写明这一段在本交易 blob 列表中的位置。合约逐个核对 `blobhash(位置 + j) == 承诺的第 (起点 + j) 个哈希`；越界时 `blobhash` 返回 0，也被拒。
- 已经交齐的对象再出现在交付里时直接跳过，同一笔交易里的其他项照常生效（审查意见 L2；以前是整笔回滚）。
- 交付不限发送者：证据核对的是内容，不是谁发的。

### 4.5 BLOBHASH 的语义和保证范围

- `BLOBHASH(i)` 只返回**当前交易**第 i 个 blob 的 versioned hash，读不到 blob 内容，也读不到别的交易的 blob。
- versioned hash = 0x01 ‖ sha256(KZG 承诺)[1:]，绑定的是 KZG 承诺；叶子里另存内容摘要，验证方解码后核对。
- 合约只保证"承诺过、格式对的数据确实发布了"；数据对不对靠验证方和仲裁复算。
- **坏证据也要报**（审查意见 M5）：链上接受了、但解码失败、摘要不符、格式或形状不符的对象，验证方和仲裁都按"残差 = UINT64_MAX"处理：报告落在用到它的最低一项检查上（x_T → 第 0 项；最终潜变量和图像 → 第 T + 1 项；中间状态 → 用到它的最小被抽中步），所有解码异常都转成这种报告，不会悄悄崩掉（`vgen.spec.check_for_leaf`，`tools/e2e_demo.py::fetch_evidence`）。
- 未被抽查的作业不发布任何状态，所以 UNAUDITED_SETTLED 只表示"没人抽查"。

### 4.6 保留期

- blob 只保留 4096 个 epoch，约 18.2 天（PeerDAS 下是数据列的服务窗口）。
- 第一个证据 blob 最早在揭示之后上链，此后所有取证、争议、上诉、仲裁必须在保留期内结束。构造函数强制：responseWindow + disputeWindow + appealWindow + arbiterWindow + retentionMargin ≤ 131,072 个区块。
- **retentionMargin 至少 13,108 个区块（保留期的 10%，约 1.8 天）**（审查意见 L3）。理由：期限按区块数算，空槽会让同样多的区块对应更长的时间（主网空槽率通常在 1%–3%）；还要留出重组、下载 blob、处理积压的时间。10% 是保守取值。

## 5. 三态裁决与参考仲裁

- **容差档**：`registerProfile(元数据哈希, τ_pass[], τ_fail[])`，按内容取哈希作编号，登记后不可改。条目编号：0 = x_T 检查，1..T = 各步，T + 1 = 图像检查。要求每项 τ_pass ≤ τ_fail，长度 = T + 2。
- **残差**：链上一律用无符号整数 = 误差 × 1e9。步的误差是 rel_eps；x_T 是与种子派生值的最大绝对差；图像是 8×8 块平均误差最大值（灰度级）；坏对象是 UINT64_MAX。
- **规则**（`report`）：残差 ≤ τ_pass → 通过（不押钱，不改状态）；≥ τ_fail → 不通过，进入上诉窗口；介于两者之间 → 灰区，自动升级。τ_pass = τ_fail 时没有灰区（x_T 检查就是 0/0）。
- **仲裁复核全部被抽查项**，按升序给出每一项的残差，全部 ≤ τ_pass 才判通过。原因：如果只复核被报告的那一项，作弊者的关联地址可以先对一个无关项提假报告占住唯一的争议位，被推翻后押金还回到自己圈子里，真正被篡改的步却再也没人能报（测试 `testAliasSacrificialClaimCannotShieldCheat`）。
- **报告被"证实"**：仲裁对被报告那一项给出的残差 > τ_pass。只有被证实的报告才拿赏金。
- **仲裁费 F**：从请求方预付的预算里出，每个作业最多一次。被驳回的报告（仲裁判通过）用自己的押金 D 偿还 F：不通过报告剩下的 D − F 给出图方，灰区报告剩下的 D − F 退回报告人（审查意见 M4：以前灰区报告不花钱，恶意报告人可以白白烧掉请求方的预算）。被罚没时，F 从罚没款里还给请求方。为此构造函数要求 disputeBond ≥ arbiterFee，且 minProverBond − bounty ≥ arbiterFee。
- **仲裁超时的默认出口：作废（VOIDED）**。所有押金和货款原样退回，不付款、不罚没，仲裁拿不到费用。理由：数值问题没被裁决，就不据此罚任何一方；没有任何一方能从仲裁失联中获利；钱不会卡死；仲裁失联公开记在链上且拿不到费用。代价：诚实出图方白干一次。

### 5.1 随机数的边界（审查意见 M1、M2）

- 抽步的随机数 = blockhash(挑战区块 + 2)。出块者（或它的构建者）在构建那个区块时可以试不同的区块内容、甚至放弃出块，从而有限度地挑选这个哈希。把多个区块哈希异或起来也没用：最后一个区块的构建者看得到前面所有的值，照样可以挑。
- 所以检出概率 p_a(k) = 1 − C(T−d, k)/C(T, k) 的前提是：出图方影响不了随机数那个区块的构建者。论文里要写明这个假设。
- 部署时的选项 [设计]：用某个预先固定的未来槽位的 RANDAO 值，通过 EIP-4788 的信标区块根在合约里证明；或者用 VRF、随机数信标（如 drand）。
- 已经修掉的问题（M2）：抽签在挑战之后才确定，挑战者无法只挑"好签"再挑战。

## 6. 结算与凭证

所有钱先记成 `credit[地址]`，收款方调用 `withdraw()`（或 `withdrawTo(另一个地址)`）自己提。每个作业有五个分开的桶：货款 P、仲裁费预算 F、出图方保证金 B、挑战押金 C、争议押金 D。下表 β' = min(β, B)。

| 结局 | 出图方 | 请求方 | 挑战者 | 报告人 | 公共池（treasury） | 仲裁 |
|---|---|---|---|---|---|---|
| UNAUDITED_SETTLED | P + B | F | — | — | — | — |
| AUDIT_PASSED | P + B | F | C | — | — | — |
| APPEAL_PASSED（驳回灰区报告） | P + B | F（由 D 偿还） | C | D − F | — | F |
| APPEAL_PASSED（驳回不通过报告） | P + B + (D − F) | F（由 D 偿还） | C | 0 | — | F |
| SLASHED：没人揭示 / 证据没交齐 | 0 | P + F | C + β' | — | B − β' | — |
| SLASHED：不通过报告未上诉 | 0 | P + F | C | D + β' | B − β' | — |
| SLASHED：仲裁判不通过，报告被证实 | 0 | P + F（F 由罚没款偿还） | C | D + β' | B − β' − F | F |
| SLASHED：仲裁判不通过，报告未被证实 | 0 | P + F（同上） | C | D | B − F | F |
| SLASHED：接单后不承诺 | 0 | P + F | — | — | B | — |
| VOIDED（仲裁超时） | B | P + F | C | D | — | — |
| CANCELLED | — | P + F | — | — | — | — |

- 赏金 β 固定，β < minProverBond，所以索赔方最多拿回自己的押金加 β，罚没款的其余部分离开出图方的关联圈子（A14）。
- 不变量测试按这张表逐个结局核对每个角色拿到的钱（第 9 节 T3）。
- **凭证**：`attestationOf(图像摘要, 出图方)` → (结局, 作业号, 结算区块)，外加按图像摘要索引的 `Attested` 事件。**只升不降**（审查意见 M3）：SLASHED 覆盖一切；AUDIT_PASSED / APPEAL_PASSED 覆盖 UNAUDITED_SETTLED / VOIDED；同级保留第一次。以前"第一次结算为准"，作弊者可以先用一个同图像的废作业结成 UNAUDITED_SETTLED，盖住之后的 SLASHED。按 (图像, 出图方) 记，是为了不让别人申领同一个图像摘要来污染诚实出图方的记录。
- **AUDIT_PASSED 的含义**：证据已发布，并在"至少有一个勤勉的验证方会复算"这一假设下没人在期限内提出有效争议。它不保证真的有人独立审计过。

## 7. 参数

构造函数一次给定（`DiffSettle.Config`）：minProverBond、challengeBond、disputeBond、bounty、arbiterFee、arbiter、treasury，以及 acceptWindow、commitWindow、challengeWindow、revealWindow、responseWindow、disputeWindow、appealWindow、arbiterWindow、retentionMargin。违反下列约束则部署失败：

- arbiter、treasury 非零；challengeBond > 0；disputeBond ≥ arbiterFee 且 > 0；bounty < minProverBond 且 minProverBond − bounty ≥ arbiterFee；
- revealWindow ∈ (2, 254)；各窗口 > 0；
- retentionMargin ≥ 13,108；responseWindow + disputeWindow + appealWindow + arbiterWindow + retentionMargin ≤ 131,072。
- 常量：T ≤ 250，k ≤ 64（`MAX_K`，限制揭示、交付、仲裁的 gas），每个对象 ≤ 64 个 blob。T = 250、k = 64 时揭示约 25 万 gas，远低于单笔 1678 万 gas 的上限 **[实测：testGasAtMaxStepsAndK]**。

| 参数 | 单元测试 | E5 基准、E8 演示 | 主网建议 [设计] |
|---|---|---|---|
| 货款 P / 仲裁费 F | 5 / 0.05 ETH | 5 / 0.05 ETH（本地链） | 按市场 |
| B / C / D / β | 1 / 0.1 / 0.2 / 0.3 ETH | 同左 | 由 E7 的可行区间决定 |
| accept / commit / challenge / reveal | 10 / 10 / 20 / 20 块 | 50 / 50 / 20 / 20 块 | 按需要 / 1 小时 / 按需要 / ≤ 253 块 |
| response / dispute / appeal / arbiter | 10 / 10 / 10 / 10 块 | 50 / 20 / 20 / 20 块 | 1 天 / 3 天 / 1 天 / 3 天（共 8 天） |
| retentionMargin | 13,108 块 | 13,108 块 | ≥ 13,108 块 |

## 8. 威胁与对策

| 编号 | 威胁 | 本合约怎么处理 | 测试 |
|---|---|---|---|
| A1–A5、A7 | 换模型、跳步、LoRA、改提示词、噪声不按种子、容差内引导 | 链上只保证被抽中的步的数据一定拿得到、格式对、报告和裁决有确定规则；能不能识别靠复算和容差（A7 只能被容差限制） | E8 跳步作弊被罚 |
| — | 低分辨率生成（更便宜、前后一致的轨迹） | 发任务时登记证据格式；交付时描述哈希、blob 数不对即拒收；验证方核对作业摘要和格式 | `testLowResolutionTrajectoryRejected`；E8 第四个作业 |
| A6 | x_T 不是种子派生的 | x_T 每次必交；x_T 检查容差 0/0 | `testReportClassificationBoundaries` |
| A8 | 事后修图 | 图像每次必交；图像叶子的内容摘要必须等于申报的图像摘要 | `testImageLeafMustMatchCommittedDigest` |
| A10 | 不交证据 / 只交摘要 / 不揭示 | 只有 blob 真的在交易里才算交付；缺任何一块都不能结案；期限后罚没；没人揭示也罚 | `testDeliverRejectsWrongOrMissingBlob`、`testPartialDeliveryCannotCloseAndTimesOut`、`testResponseTimeoutSlashes`、`testUnrevealedChallengeSlashes` |
| A11 | 操纵挑战随机数 | 抽签在挑战之后；出块者挑哈希的问题见 5.1 节 | `testDrawIsFixedAfterTheChallenge` |
| A12 | 拼接、重排状态 | 叶子号写进叶子本身，同时由 Merkle 位置约束 | `testDeliverRejectsForgedLeafFields` |
| A13 | 承诺后改作业描述 | 0 号叶子必须等于请求方发布的作业摘要；验证方核对作业描述的摘要 | `testCommitChecks` |
| A14 | 关联地址自己挑战自己、再弃答 | 索赔方最多拿回押金 + β < B；货款退请求方；其余进公共池 | `testSelfChallengeByRelatedAddressIsUnprofitable`，`invariant_selfChallengeUnprofitable` |
| — | 关联地址占争议位 | 仲裁复核全部被抽查项；未被证实的报告拿不到赏金 | `testAliasSacrificialClaimCannotShieldCheat` |
| — | 恶意灰区报告烧掉请求方的仲裁费 | 被驳回时押金 D 偿还 F | `testGreyEscalationThenPaid` |
| — | 用废作业盖住罚没记录 | 凭证只升不降 | `testAttestationIsMonotone` |
| — | 收款方拒收（合约钱包回滚） | 结算从不转账，只记余额 | `testRefusalToReceiveDoesNotBlockSettlement` |
| — | 重入 | 提款先清零再转账，并有 transient 锁；测试区分两者 | `testWithdrawReentrancyHitsTheLock` |
| — | 强制转入 ETH（SELFDESTRUCT） | 余额 ≥ 负债；多出来的钱不欠任何人，不影响记账 | `testForcedEtherKeepsAccounting` |
| — | 重复结算 | 结算后为 Closed，所有出口都要求非终态 | `testDuplicateSettlementAttempts`，`invariant_settledAtMostOnce` |
| — | 仲裁失联 | 期限后作废，全部退回 | `testArbiterTimeoutVoids` |
| — | 报告被抢跑（M6） | **没有修**：内存池里的报告可以被抄走抢先提交，关联地址也可以抢先占住争议位（仲裁复核全部项，所以藏不住作弊，但诚实验证方拿不到赏金），这会加重"验证者困境"。办法是绑定报告人地址的先承诺后揭示报告 [设计] | — |

**Codex 第三轮第 2 节列出的缺口**：

| 缺口 | 修法 |
|---|---|
| 关联地址挑战后弃答可拿回罚没款 | 赏金封顶（押金 + β，β < B），其余进公共池，货款退请求方 |
| respond 只验摘要、无挑战也能结案 | 证据必须以 blob 发布、格式符合作业登记、逐个核对 BLOBHASH；未抽查的结案明确记为 UNAUDITED_SETTLED |
| Disputed 没有仲裁超时出口 | 仲裁窗口过后任何人可调用 `timeout`，作业作废、全部退回 |
| 收款方拒收导致整笔回滚 | 全部改为待提取余额，收款方自己提 |
| 挑战者与争议者押金混账 | 五个桶分开记账 |
| 没有货款托管 | `postJob` 托管货款和仲裁费预算 |

## 9. 性质与测试的对应（E6）

PREREG 第 5 节 E6 的性质清单：

| 性质 | 不变量（handler 随机交错调用） | 单元测试 |
|---|---|---|
| 资金守恒 | `invariant_conservation`：合约余额 ≥ 负债；负债 = 各作业的桶 + 各账户余额；余额 = 累计存入 − 累计提走 + 强制转入（handler 会用 SELFDESTRUCT 强制转钱） | 各流程测试末尾 `_solvent()`；`testForcedEtherKeepsAccounting` |
| 每个作业至多结算一次 | `invariant_settledAtMostOnce`：对已结作业再调用 finalize / timeout / cancel / arbitrate 只要有一次成功就判失败；结局不再变；已结作业的桶全为 0 | `testDuplicateSettlementAttempts` |
| 没交证据不能正常结案 | `invariant_noCloseWithoutEvidence`：AUDIT_PASSED / APPEAL_PASSED 时必交对象全部到齐，且每个对象的每个 blob 都由 handler 放进过某笔交易（记录 `vm.blobhashes` 的幽灵变量）；handler 还会发错 blob、缺 blob、位置越界、伪造字段、换格式、改哈希列表的交付，只要被接受就判失败 | `testPartialDeliveryCannotCloseAndTimesOut` 等 |
| 各角色分开记账 | `invariant_roleSeparatedAccounting`：每个阶段的桶与阶段一致；每次结算按第 6 节的表逐个角色核对实际到账 | 各流程测试逐项核对分账 |
| 每个非终态在期限后都有出口 | `invariant_exitsAfterDeadline`：把时间推过任一作业的期限，由无关地址调用出口，必须成功并结案 | `testExitsOfEarlyStages` 等 |
| 收款方拒收不阻塞结算 | 同上（出图方之一是拒收合约），拒收方提款失败时余额保留 | `testRefusalToReceiveDoesNotBlockSettlement` |
| 关联地址自己挑战自己、再弃答不能获利 | `invariant_selfChallengeUnprofitable`：出图方与其关联地址在每个被罚作业上的净收支 < 0 | `testSelfChallengeByRelatedAddressIsUnprofitable` |

**测试规模和结果** [实测]：

- `forge test`：51 个测试全部通过。SpotCheck v1 12 个；DiffSettle 单元测试 37 个（含 1 个模糊测试：新的 `challengeSteps` 与 v1 合约逐一比对 256 组随机输入；1 个 gas 上限测试）；覆盖检查 1 个；不变量套件 1 个，含 6 条不变量，64 轮 × 400 次调用 = 25,600 次随机调用，0 次回滚。
- Python：`tests/test_blob.py` 22 个、`tests/test_spec_v2.py` 12 个，连同原有的 test_spec / test_trace / test_engine 共 77 个，76 个通过、1 个跳过（ckzg 未安装）。

**不是空转的证据**：

- **T5：随机运行里 handler 自己的计数**（`results/chain/invariant_action_counts.md`）：每种操作、每种结局都出现过，但深层路径出现得少：上诉 7 次、仲裁 4 次、APPEAL_PASSED 3 次、VOIDED 6 次；关联地址参与的罚没 16 次；错误交付 16 次全部被拒。大多数作业以 CANCELLED 结束（1,043 次），因为随机的时间推进会让很多作业在接单前过期。
- **覆盖检查** `DiffSettleHandlerCoverageTest`：固定的伪随机序列（5 套新系统、各 1000 步）驱动同一个 handler，要求每种操作、每种结局、关联地址参与的罚没都至少出现一次，且所有性质成立。
- **变异检查**（`contracts/script/mutation_check.py`，结果在 `results/chain/mutation_check.md`，跑完恢复原文件）：植入 9 个已知缺陷，9 个都被抓到。

| 植入的缺陷 | 抓到它的测试（节选） |
|---|---|
| 赏金不封顶 | `invariant_selfChallengeUnprofitable`、`invariant_roleSeparatedAccounting` 及 7 个单元测试 |
| 证据没交齐也能 finalize | 单元测试 `testPartialDeliveryCannotCloseAndTimesOut`（随机运行里没碰到） |
| 结算时忘了清争议押金桶 | `invariant_conservation`、`invariant_settledAtMostOnce` |
| 改回直接转账 | `invariant_conservation` 及 10 个单元测试 |
| 已结作业还能再 timeout | `invariant_settledAtMostOnce`、`testDuplicateSettlementAttempts` |
| 跳过 BLOBHASH 检查 | `testDeliverRejectsWrongOrMissingBlob`、覆盖检查 |
| 不核对证据格式（H1） | `testLowResolutionTrajectoryRejected` |
| 被驳回的灰区报告不偿还仲裁费（M4） | `testGreyEscalationThenPaid`、覆盖检查 |
| 凭证改回"第一次为准"（M3） | `testAttestationIsMonotone` |

不变量的随机运行单独并不能抓住每个缺陷（例如第 2、6、8 项主要靠单元测试和覆盖检查），所以三类测试要一起看。Halmos 没有安装，按要求跳过；本文不称"形式化证明"。

## 10. 成本（E5）

全部数字 **[实测]** 来自 `results/chain/costs.json` / `costs.md`（`tools/chain_bench.py`，本地 anvil，prague 硬分叉，真实 blob 交易）；上一版合约的结果留在 `results/chain/costs_prev_round.json` 作对比。T = 30 步；状态和图像是按尺寸生成的合成数组（链上成本只取决于大小）；KZG 承诺真实。测量前先预热（发一个作业再取消），每条路径换一个出图方账户。

**一次性成本**：部署 4,064,190 gas（上一版 3,689,187）；登记一个 T = 30 的容差档 489,555 gas。

**单笔交易**（SD1.5，k = 4 的被抽查路径）：postJob 217,121（上一版 166,969：多了证据格式的两个存储槽和结构体参数）；accept 61,492；commit 113,671；challenge 49,330；reveal 113,279（抽步和写掩码从 challenge 挪到这里）；三笔 blob 交付 177,947 / 150,291 / 77,871（共 16 个 blob）；finalize 135,435；每次提款约 33k–36k。

**整条路径**（含各方提款；括号里是上一版）：

| 路径（k = 4） | SD1.5 执行 gas | SD1.5 blob | SDXL 执行 gas | SDXL blob |
|---|---|---|---|---|
| 正常（未被抽查） | 574,252（523,631） | 0 | 574,216（523,595） | 0 |
| 被抽查、审计通过 | 1,201,254（1,124,479） | 16 | 1,647,145（1,479,354） | 55 |
| 不通过 → 上诉 → 仲裁推翻 | 1,452,126（1,356,005） | 17 | 1,819,779（1,765,630） | 52 |
| 灰区 → 升级 → 通过 | 1,457,482（1,318,942） | 16 | 1,845,661（1,673,974） | 52 |
| 不通过、不上诉 → 罚没 | 1,379,117（1,260,547） | 17 | 1,745,861（1,636,836） | 52 |
| 揭示后不交证据 → 罚没 | 796,801（711,460） | 0 | 795,826（710,362） | 0 |
| 没人揭示 → 罚没（新） | 682,546 | 0 | 682,510 | 0 |
| 仲裁超时 → 作废 | 1,359,480（1,281,604） | 16 | 1,746,722（1,636,615） | 52 |

- 比上一版贵 3%–15%，主要来自 postJob 登记证据格式（约 +50k）和多出一笔 reveal 交易（约 +21k 基础费，抽步本身是从 challenge 挪过来的）。
- 抽查步数：SD1.5 k = 1 / 2 / 4 / 8 为 1,055,527 / 1,131,242 / 1,201,254 / 1,410,502 gas（blob 11 / 13 / 16 / 24）；SDXL 为 1,389,379 / 1,418,858 / 1,647,145 / 1,849,855 gas（blob 37 / 40 / 55 / 70）。
- **每条路径抽中的步不同**（随机数来自区块哈希，本地链上无法固定），所以交付的对象数不同，表里写的是各路径的实际值；同一路径跑两次，k = 4 的被抽查路径是 1,201,254（10 个对象）对 1,221,815（11 个对象）。
- **稳态检查**：正常路径先后跑两次，gas 完全相同（SD1.5 两次都是 574,252，SDXL 两次都是 574,216），所以预热后的数字就是稳态值。

**换算成 ETH**（每个作业，执行 gas 价 × blob 基础费；† = blob 基础费低于 EIP-7918 下限）：

| 情景 | SD1.5 正常 | SD1.5 被抽查 | SDXL 被抽查 |
|---|---|---|---|
| 1 gwei / 1 wei | 0.00057 | 0.00120† | 0.00165† |
| 10 gwei / 1 gwei | 0.00574 | 0.01411 | 0.02368 |
| 30 gwei / 10 gwei | 0.01723 | 0.05701 | 0.12150 |

- **EIP-7918 下限**：Osaka 之后 blob 基础费不会低于约"执行基础费 / 16"。按表中的执行价算，1 wei 的 blob 费在三个执行价下都低于下限，30 gwei 时 1 gwei 的 blob 费也低于下限（下限约 1.9 gwei）；这些格子在 `costs.md` 里用 † 标出，只作对照。
- blob 费用在 blob 基础费高时占大头：SD1.5 一次应答 16 个 blob = 2,097,152 blob gas，10 gwei 时 0.021 ETH，比执行 gas 还多。图像本身占 7 个（SDXL 25 个）blob。

**摊到每张图**（10 gwei / 1 gwei，审计通过）：

| | q = 0.01 | q = 0.1 | q = 1 |
|---|---|---|---|
| SD1.5，N = 1（实测组合） | 0.00583 | 0.00658 | 0.01411 |
| SD1.5，N = 1000（**推算下界**） | 0.000097 | 0.00092 | 0.0091 |
| SD1.5，N = 1000，每张图另写凭证（推算） | 0.00032 | 0.00114 | 0.0094 |
| SDXL，N = 1（实测组合） | 0.00592 | 0.00754 | 0.02368 |
| SDXL，N = 1000（**推算下界**） | 0.00020 | 0.00190 | 0.0190 |

N = 1 是 (1 − q) × 正常路径 + q × 被抽查路径。N > 1 是推算下界：合约没有实现批量承诺，假设一个批量扩展让整批共用正常路径的成本，每个被审计的作业另付实测的增量，再加每层批量 Merkle 树每个交付对象约 700 gas；如果凭证仍按每张图单独写，每张图还要多约 22,100 gas（单列一行）。完整网格在 `costs.json`。

**出图方的承诺开销**：T = 30 时 32 个对象，用 Foundry 后备路径 4 个并行进程，SD1.5 15.4 秒、SDXL 约 19 秒 **[实测，含每次启动进程和加载可信设置的开销，是上界]**。

**和 v1 试点比**：`SpotCheck` 在 T = 30、k = 4 时 commit + challenge + respond + finalize 共 473,574 gas（`results/gas.md`），但它没有托管、不交数据、直接转账。

## 11. 端到端演示（E8）

**[实测]** `tools/e2e_demo.py`，结果在 `results/e2e/`（`E2E.md`、`e2e_results.json`、四张图、标定明细）。上一版合约的 SD1.5 演示结果留在 `results/e2e/prev_round_sd15/`。

**设置**：SD1.5（本地只读缓存，UNet、VAE、CLIP-L 全部 fp32），128 px、潜变量 [1, 4, 16, 16]、8 步 Euler ancestral、CFG 7.5，只用 CPU（4 线程，CUDA_VISIBLE_DEVICES 为空）；加载时空闲内存 9.0 GB。每个作业抽查 k = 4 步。出图方和参考仲裁用同一参考配置（SDPA），验证方用经典注意力实现（一种良性差异）。

**容差档在演示作业之前定好**：2 个标定提示词 × 2 种良性 CPU 变体，每步 τ_pass = 3 × 最大 rel_eps，τ_fail = 2 × τ_pass；x_T 为 0/0；图像检查 τ_pass = max(3 × 标定最大值, 1 个灰度级)。各步 τ_pass 在 2.9e-05 到 0.00012 之间（链上整数见 `E2E.md`）。

| 作业 | 做法 | 抽中的步 | 验证方看到的 | 链上结局 / 凭证 | 区块数 | gas（含提款） | blob |
|---|---|---|---|---|---|---|---|
| A_honest | 正常生成 | 4, 8, 7, 3 | 第3步 1e-05, 第4步 9.8e-06, 第7步 1.7e-05, 第8步 3.7e-05 | AUDIT_PASSED / AUDIT_PASSED | 31 | 1,038,087 | 8（2 笔） |
| B_skip_cheat | 只在第 1、4、7 步调用网络，其余复用上一步 | 6, 4, 1, 2 | 第1步 7.2e-06, 第2步 1.2, 第4步 3.5e-06, 第6步 0.36；报告第 2 项（fail） | SLASHED / SLASHED | 32 | 1,154,149 | 9（2 笔） |
| C_grey_appeal | 诚实出图；验证方一侧加模拟扰动（相对大小 √(τ_pass·τ_fail)） | 2, 8, 3, 1 | 第1步 6.2e-05, 第2步 5.1e-05, 第3步 4.2e-05, 第8步 0.00017；参考仲裁复核 6 项：第1步 2.4e-08, 第2步 3.1e-08, 第3步 4.6e-08, 第8步 3.1e-06，全部 ≤ τ_pass；报告第 1 项（grey） | APPEAL_PASSED / APPEAL_PASSED | 11 | 1,205,741 | 7（2 笔） |
| D_lowres_cheat | 按一半边长生成（潜变量 [1, 4, 8, 8]，UNet 计算量约 1/4） | 3, 8, 2, 6 | 合约拒收交付（BadDescriptor）；验证方按作业格式检查也拒收 | SLASHED / SLASHED | 59 | 892,072 | 0（0 笔） |

- 验证方的取证：核对作业描述的摘要等于链上的作业摘要；从链上读根；核对每个打开与根一致、格式符合作业、blob 哈希确实出现在交付交易里；用 `anvil_getBlobByHash` 下载、解码、核对内容摘要；最后从承诺的状态单步重算。任何一步失败都按 UINT64_MAX 报告（这次四个作业里没有出现链上已接受、但解码失败的对象）。
- 低分辨率作业被拒收的那笔交付交易仍然上链并付了费（gas 97,150，6 个 blob）；之后应答窗口期满，任何人调用 timeout 罚没。
- 区块数主要是等窗口：诚实作业等争议窗口，跳步作弊等上诉窗口，低分辨率作弊等应答窗口；灰区作业由仲裁立即裁决。
- **各方资金（全部作业合计，不含交易费）**：请求方 -10.00 ETH；诚实出图方 +10.00；作弊出图方 -2.00（两份保证金）；验证方 +0.55；仲裁 +0.05；公共池 +1.40。
- 用时：全程 1457 秒，其中约 22 分钟是在等空闲内存升到 8 GB（其他程序占用）；从开始加载模型到四个作业结束约 2.3 分钟（模型加载 37 秒、标定 28 秒）。
- 四个结局都符合预期。跳步作弊必然被抽中是有意选的参数（只有 3 步真算、k = 4）；灰区是模拟的验证方偏差，不是实测的硬件差异。
- `results/e2e/tiny_smoke/` 是用小型测试模型跑的流程检查，不作为 E8 的结果。

## 12. 已知局限

1. **参考仲裁是可信的单一地址**，委员会、抽签、质押只在 E7 里做数值模拟。仲裁与请求方串通拖到超时，请求方可以免费拿到图。
2. **随机数可被出块者有限地挑选**（5.1 节）；p_a(k) 假设出图方影响不了那个区块的构建者。
3. **报告可被抢跑**，先承诺后揭示的报告没有实现（第 8 节 M6）。
4. **诚实出图方必须在线**：揭示窗口（没人揭示就罚出图方）、应答窗口（交证据）、上诉窗口（回应不实的"不通过"报告）内都要在线，否则可能被罚（审查意见 L5）。
5. **blob 只保留约 18.2 天**，之后证据取不到，长期归档没有实现 [设计]。
6. **BLOBHASH 只证明"发布了"**，看不到 blob 内容；本地 anvil 验证 KZG 证明，但不模拟网络层的数据可用性采样。单元测试里的 `vm.blobhashes` 只是设定哈希。
7. **链和格式**：测量用 prague 硬分叉和 EIP-4844 旧格式 sidecar；主网 Osaka 之后 sidecar 改为 EIP-7594 格式，blob 基础费有 EIP-7918 下限（成本表已标出低于下限的格子）。没有部署到测试网或主网。
8. **KZG 库**：`ckzg` 没装，实际只用了 Foundry 后备路径；`ckzg` 路径没有测过。
9. **没有链上批量承诺**：N > 1 的摊算是推算，而且是下界。
10. **验证方是否勤勉不强制**；AUDIT_PASSED 的含义见第 6 节。
11. **凭证**：作业号上的结局才是权威记录；别人申领同一图像摘要的问题没有彻底解决（要靠图像元数据写明作业号）。
12. **参数是全局的**：最低保证金、赏金、押金在部署时定死。
13. **期限按区块数算**，靠 retentionMargin 兜住空槽。
14. **随机测试的深度**：不变量测试是有限次数的随机测试，不是证明；深层路径（上诉、仲裁、作废）在随机运行里出现得少（第 9 节的计数），主要由单元测试和固定序列的覆盖检查兜住。没有跑 Halmos。
15. UNAUDITED_SETTLED 只表示"没人抽查、按期结算"，不能当作审计结论。

## 13. 与简报的偏离

| 简报 | 实际 | 原因 |
|---|---|---|
| 随机数取承诺后的区块 | 取挑战后的区块，由 `reveal` 抽步 | 审查意见 M2：否则抽签在挑战前就公开 |
| 仲裁报告"一个残差" | 仲裁报告每个被抽查项的残差，全部 ≤ τ_pass 才通过；被报告那一项的残差决定报告是否被证实 | 防止占争议位；灰区报告要据此偿还仲裁费（M4） |
| 被推翻的"不通过"报告，押金归出图方 | 押金先偿还仲裁费，余下归出图方 | 否则关联地址可以零成本消耗请求方的预算 |
| 灰区经仲裁上诉一次，费用来自预算 | 同上；但被驳回的灰区报告用押金偿还仲裁费 | 审查意见 M4 |
| 凭证：图像摘要 → 状态 | (图像摘要, 出图方) → 状态，只升不降；另有按图像摘要索引的事件 | 审查意见 M3；防止他人污染记录 |
| 四种凭证状态 | 另加 VOIDED（仲裁超时） | 仲裁超时的默认出口需要一个如实的状态 |
| "通过"报告带押金 | 通过报告不带押金、不改状态 | 它没有任何后果 |
| 批量根（可选） | 没做 | 每个作业有自己的托管和凭证；成本表里 N > 1 写成推算下界 |
| 演示三个作业 | 四个：另加低分辨率作弊 | 复现审查意见 H1 |
| 演示的灰区 | 验证方一侧的模拟扰动 | 简报允许；出图方一侧的扰动会被仲裁判不通过 |
| 跳步作弊 | 8 步里只算第 1、4、7 步 | k = 4 时必然抽中被跳的步 |
| 改造试点合约 | 新写 `DiffSettle.sol`，`SpotCheck.sol` 原样保留 | 保留 v1 基线 |

## 14. 复现

只用 CPU，先清空 CUDA_VISIBLE_DEVICES。

```bash
# 合约测试（单元、模糊、blob、不变量、覆盖检查、gas 上限）；不变量每轮的操作计数写入 results/chain/invariant_action_counts.csv
cd contracts && ~/.foundry/bin/forge test
# 变异检查（约 10 分钟，结果写入 results/chain/mutation_check.md，结束后恢复合约原文件）
.venv/Scripts/python.exe contracts/script/mutation_check.py
# Python 测试（含 tests/test_blob.py、tests/test_spec_v2.py）
CUDA_VISIBLE_DEVICES= .venv/Scripts/python.exe -m pytest tests/test_blob.py tests/test_spec_v2.py tests/test_spec.py tests/test_trace.py tests/test_engine.py
# 重新生成 Golden.sol / GoldenV2.sol（需要 Foundry 的 cast 来算 KZG）
.venv/Scripts/python.exe tools/make_golden.py
# E5 成本（约 6 分钟，自己起停 anvil）
CUDA_VISIBLE_DEVICES= .venv/Scripts/python.exe tools/chain_bench.py
# E8 演示（SD1.5 128 px，约 2–3 分钟；空闲内存不足 8 GB 时等待，超时后改用小模型并写明）
CUDA_VISIBLE_DEVICES= .venv/Scripts/python.exe tools/e2e_demo.py
```

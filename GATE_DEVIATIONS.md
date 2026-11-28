# GATE_DEVIATIONS.md：关卡实验的偏离记录

GATE.md 已冻结（SHA-256 见 `GATE.sha256`）。按其第 0 段的规定，凡因客观原因与 GATE.md 不完全一致的做法，都逐条记在这里，不改 GATE.md 本身。每条写明：是什么、为什么、对判定有没有影响、哪天在看到数据之前还是之后决定的。

## D1 B 机型号：A800 80GB（2026-11-21 决定，在任何数据之前）

- **GATE.md 原文**：第 3 节 B 机优先顺序为 A100 → L40S → H800 → RTX 3090。
- **实际**：B 机计划用 AutoDL 上的 A800 80GB。
- **原因**：A800 是 A100 的国内版，同为 Ampere 架构的 GA100 芯片，计算单元与 A100 相同，主要区别是卡间互联带宽更低，本实验用不到卡间互联。它在 AutoDL 上有货、价格可接受。
- **影响**：GATE 的硬性要求是"两种不同型号"。4090（Ada 架构）加 A800（Ampere 架构）满足这一要求，判定规则不受影响。
- **待补**：实际租到的型号、驱动版本、CUDA 版本，开机后由 `deploy/verify_env.py` 记录。如果最终租的不是 A800，在此更新。

### D1 补记：实际硬件（2026-11-22，开机后由 verify_env.py 记录，数据产生前仅记录不改动）

- **机器 A**：NVIDIA GeForce RTX 4090 24GB，驱动 580.105.08（驱动报告 CUDA 13.0）。
- **机器 B**：NVIDIA A800-SXM4-80GB，驱动 580.126.09（驱动报告 CUDA 13.0）。
- **实际运行软件**：torch 2.6.0+cu124（CUDA 12.4 wheel），与 GATE.md 第 3 节规定的 torch 2.6.0 CUDA 版一致；驱动 580 满足 CUDA 12.x 次版本兼容，cu124 wheel 正常运行。
- **结论**：B 机为 A800-SXM4-80GB，属 D1 预登记的 A100 类（GA100 芯片），“两种不同型号”（Ada + Ampere）满足，判定规则不受影响。原件：两台 env/verify.json 与 nvidia_smi.txt（results/cloud_merged/env/、results/cloud_merged/share/vgen/results/env/）。

## D2 VAE 解码设备：GPU（2026-11-21 决定，在任何数据之前）

- **GATE.md 原文**：第 3 节规定 VAE 解码用 fp32，没有规定设备。
- **实际**：所有解码都在产出该潜变量的那台机器的 GPU 上做，fp32、TF32 关（`VGEN_GATE_VAE_DEVICE=cuda`）。执行器原先默认在 CPU 上解码。
- **原因**：按算力粗估，CPU 解码会让 A 机多出 10 小时以上（主要是 SDXL），两天的排程放不下。
- **影响**：只影响条件二的整图 PSNR 和 VAE 副分析的数值，判定规则、样本、设置都不变。两台机器用同一设置。E0 冒烟会实测 GPU 与 CPU 解码之间的像素差和耗时。
- **相关**：`docs/PREREG_ADDENDUM.md` 第 0 节；`docs/GATE_RUNNER_CHANGES.md` 第 3 条。

## D3 关卡执行器的修正（不改任何判定规则）

逐条见 `docs/GATE_RUNNER_CHANGES.md`。截至 2026-11-21：
- 单元文件名改为可移植写法：原写法在 Linux 和 Windows 上都写不出文件，单元内容不变；
- LCM-LoRA 离线加载时显式指定权重文件名；
- 依独立代码审查补上的健壮性修正（参考文件原子写入、显存不足时写标记后继续、分析前检查完整性），完成后在 GATE_RUNNER_CHANGES.md 补记。

## D4 显存不足（OOM）的记录方式

GATE.md 第 6 节只规定了 NaN/Inf，没有规定显存不足。处理方式见 `docs/PREREG_ADDENDUM.md` 第 0 节：
- 该设置记为"未评估"，不改设置去凑数；
- 任一良性设置未评估时，该模型的条件一判为"未完成"，不按剩余设置宣布过关，剩余设置的结果只报告。
- 如果实际发生，在此逐条补记：模型、设置、显存峰值。

# E0 冒烟测速：A 机（自动生成，只用于排程）

- GPU：NVIDIA GeForce RTX 4090；模式：real；总耗时 6.0 分钟
- 提示词：2 条内置句子（不是 PartiPrompts）；步数：{'sd15': 30, 'sdxl': 30}
- 开始时显存：{'gpu_free_gb': 23.13153076171875, 'gpu_total_gb': 23.5164794921875}

## 需要注意

- 没有 OOM、NaN 或报错。

## fp32 UNet 副本常驻时的 fp32 VAE 解码（关卡 B5、B6、B10 用 GPU 解码时的最坏情形）

| 模型 | 设置 | 常驻 | 状态 | 秒 | 解码时峰值显存 GB（reserved） | 显存总量 GB |
|---|---|---|---|---|---|---|
| sd15 | B5 | fp16 base + this fp32 copy | ok | 0.06 | 6.0 | 23.5 |
| sd15 | B6 | fp16 base + this fp32 copy | ok | 0.07 | 6.0 | 23.5 |
| sdxl | B5 | fp16 base + this fp32 copy | ok | 0.27 | 18.2 | 23.5 |
| sdxl | B6 | fp16 base + this fp32 copy | ok | 0.27 | 18.2 | 23.5 |

## 各设置

| 模型 | 设置 | 状态 | 秒/CFG 步（中位数） | 首次调用（秒） | 峰值显存 GB（reserved） | 加载（秒） | 备注 |
|---|---|---|---|---|---|---|---|
| sd15 | R | ok | 0.0276 | 0.310 | 1.8 | 4.1 | R* = gate R = E2 A-fp16; E3; E4 honest |
| sd15 | R_ddim | ok | 0.0276 | 0.039 | 2.1 | — | gate DDIM side analysis |
| sd15 | verify | ok | 0.1981 | 0.034 | 2.1 | — | single-step check under R* |
| sd15 | B1 | ok | 0.0794 | 0.104 | 4.3 | — |  |
| sd15 | B2 | ok | 0.0362 | 0.047 | 3.0 | — |  |
| sd15 | B3 | ok | 0.0275 | 0.033 | 2.1 | — |  |
| sd15 | B7 | ok | 0.0676 | 0.092 | 2.5 | — |  |
| sd15 | B8 | ok | 0.0523 | 0.137 | 2.0 | — |  |
| sd15 | skip_even | ok | 0.0277 | 0.032 | 2.1 | — |  |
| sd15 | prompt_swap | ok | 0.0275 | 0.039 | 2.1 | — |  |
| sd15 | cfg_half | ok | 0.0274 | 0.031 | 2.1 | — |  |
| sd15 | steer | ok | 0.1086 | 0.030 | 2.1 | — | E4 steering, 2 CFG calls/step |
| sd15 | B4 | ok | 0.0266 | 0.080 | 3.7 | 0.6 | = E2 A-bf16 |
| sd15 | B5 | ok | 0.0648 | 0.076 | 6.0 | 0.8 | = E2 A-fp32 |
| sd15 | B6 | ok | 0.0520 | 0.081 | 6.0 | 0.8 |  |
| sd15 | S1 | ok | 0.0267 | 0.031 | 3.7 | 1.0 |  |
| sd15 | S2 | ok | 0.0267 | 0.030 | 3.7 | 0.6 |  |
| sd15 | synlora | ok | 0.0268 | 0.033 | 3.7 | 0.6 | random LoRA rel 0.1 |
| sd15 | int8 | ok | 0.0270 | 0.029 | 3.8 | 0.6 |  |
| sd15 | lcm | ok | 0.0267 | 0.031 | 3.7 | 2.9 | LCM-LoRA weight 1.0 |
| sd15 | distilled | ok | 0.0162 | 0.019 | 3.0 | 0.5 |  |
| sdxl | R | ok | 0.1170 | 0.132 | 5.2 | 2.2 | R* = gate R = E2 A-fp16; E3; E4 honest |
| sdxl | R_ddim | ok | 0.1171 | 0.118 | 5.6 | — | gate DDIM side analysis |
| sdxl | verify | ok | 0.2358 | 0.118 | 5.6 | — | single-step check under R* |
| sdxl | B1 | ok | 0.3692 | 0.375 | 8.2 | — |  |
| sdxl | B2 | ok | 0.1661 | 0.169 | 6.5 | — |  |
| sdxl | B3 | ok | 0.1213 | 0.121 | 5.6 | — |  |
| sdxl | B7 | ok | 0.4454 | 0.452 | 6.9 | — |  |
| sdxl | B8 | ok | 0.1364 | 0.162 | 5.3 | — |  |
| sdxl | skip_even | ok | 0.1180 | 0.118 | 5.6 | — |  |
| sdxl | prompt_swap | ok | 0.1181 | 0.118 | 5.6 | — |  |
| sdxl | cfg_half | ok | 0.1182 | 0.118 | 5.6 | — |  |
| sdxl | B4 | ok | 0.1153 | 0.128 | 10.3 | 2.5 | = E2 A-bf16 |
| sdxl | B5 | ok | 0.3861 | 0.387 | 18.2 | 2.4 | = E2 A-fp32 |
| sdxl | B6 | ok | 0.2985 | 0.316 | 18.2 | 2.6 |  |
| sdxl | S1 | ok | 0.1174 | 0.124 | 10.3 | 2.3 |  |
| sdxl | S2 | ok | 0.1176 | 0.122 | 10.3 | 2.3 |  |
| sdxl | synlora | ok | 0.1175 | 0.125 | 10.3 | 2.9 | random LoRA rel 0.1 |
| sdxl | int8 | ok | 0.1177 | 0.125 | 10.5 | 2.3 |  |
| sdxl | lcm | ok | 0.1168 | 0.124 | 10.3 | 6.7 | LCM-LoRA weight 1.0 |
| sdxl | distilled | ok | 0.0749 | 0.081 | 8.0 | 1.3 |  |

## VAE 解码（fp32）

| 模型 | 本机设备解码（秒） | CPU 解码（秒，关卡默认） | fp16 解码 NaN | bf16 解码 NaN |
|---|---|---|---|---|
| sd15 | 0.060 | 3.75 | False | False |
| sdxl | 0.266 | 14.82 | True | False |

## 整个队列的预计时长（推算，未加余量，不含等待另一台机器）

| 阶段 | 模型 | UNet（h） | 加载（h） | 解码（h，关卡 CPU 解码） | 合计（h，关卡 CPU 解码） | 合计（h，关卡 GPU 解码） | 用 R 代替的设置 |
|---|---|---|---|---|---|---|---|
| gate_sd15 | sd15 | 0.76 | 0.00 | 1.46 | 2.22 | 0.79 | — |
| gate_sdxl | sdxl | 3.51 | 0.01 | 5.76 | 9.29 | 3.63 | — |
| e3_calib_produce | sd15 | 0.01 | 0.00 | 0.00 | 0.01 | 0.01 | — |
| e3_calib_verify | sd15 | 0.13 | 0.00 | 0.00 | 0.13 | 0.13 | — |
| e3_test_produce | sd15 | 0.07 | 0.00 | 0.01 | 0.07 | 0.07 | — |
| e3_test_verify | sd15 | 0.50 | 0.00 | 0.01 | 0.50 | 0.50 | — |
| e2_produce_sd15 | sd15 | 0.02 | 0.00 | 0.00 | 0.02 | 0.02 | — |
| e2_verify_sd15 | sd15 | 0.12 | 0.00 | 0.00 | 0.12 | 0.12 | — |
| e2_produce_sdxl | sdxl | 0.05 | 0.00 | 0.00 | 0.06 | 0.06 | — |
| e2_verify_sdxl | sdxl | 0.31 | 0.00 | 0.00 | 0.31 | 0.31 | — |
| e2b_regen | sd15 | 0.02 | 0.00 | 0.00 | 0.02 | 0.02 | — |
| e2b_verify | sd15 | 0.08 | 0.00 | 0.00 | 0.08 | 0.08 | — |
| e4_produce | sd15 | 0.34 | 0.00 | 0.00 | 0.39 | 0.39 | — |

- **合计（关卡 CPU 解码，即现行默认）：13.2 h**
- 合计（若批准关卡改用 GPU 解码）：6.1 h
- 当前配置 VGEN_GATE_VAE_DEVICE = cuda


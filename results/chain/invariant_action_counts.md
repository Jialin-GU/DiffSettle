# 不变量测试里 handler 自己记录的操作次数

来源：`forge test` 的 `DiffSettleInvariantTest`，每轮结束时由 `afterInvariant` 写一行到 `invariant_action_counts.csv`；共 69 行。"成功次数"只数真正改变了状态的调用（选到不合适阶段的作业时 handler 直接返回，不计数）。[实测]

| 操作 / 结局 | 成功次数合计 | 出现过的轮数 |
|---|---|---|
| post | 2,302 | 69 |
| cancel | 562 | 66 |
| accept | 642 | 68 |
| commit | 291 | 68 |
| challenge | 144 | 60 |
| reveal | 91 | 50 |
| deliver | 66 | 39 |
| deliverBad | 16 | 11 |
| claim | 14 | 12 |
| passReport | 47 | 17 |
| appeal | 7 | 6 |
| arbitrate | 4 | 3 |
| finalize | 13 | 13 |
| timeout | 170 | 60 |
| resettle | 741 | 66 |
| exit | 724 | 69 |
| withdraw | 405 | 65 |
| withdrawRefused | 54 | 32 |
| forceSend | 1,172 | 65 |
| aliasSlashes | 16 | 16 |
| UNAUDITED_SETTLED | 111 | 58 |
| AUDIT_PASSED | 28 | 22 |
| APPEAL_PASSED | 3 | 3 |
| SLASHED | 282 | 67 |
| VOIDED | 6 | 5 |
| CANCELLED | 1,043 | 67 |

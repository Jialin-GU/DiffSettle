# 变异检查（contracts/script/mutation_check.py）

每次在 `src/DiffSettle.sol` 里植入一个已知缺陷，跑单元测试和不变量测试（32 轮 × 300 次调用），记录哪些测试失败，然后恢复原文件。[实测]

| 植入的缺陷 | 抓到它的测试 |
|---|---|
| uncapped bounty (claimant takes the whole bond) | `invariant_roleSeparatedAccounting`, `invariant_selfChallengeUnprofitable`, `testClaimFailAcceptedSlashes`, `testClaimFailAppealUpheld`, `testGreyEscalationThenSlashed`, `testHandlerReachesEveryPath`, `testResponseTimeoutSlashes`, `testSelfChallengeByRelatedAddressIsUnprofitable`, `testUnrevealedChallengeSlashes` |
| finalize without complete evidence | `testPartialDeliveryCannotCloseAndTimesOut` |
| claim bond bucket not cleared at settlement | `invariant_conservation`, `invariant_settledAtMostOnce` |
| push payment to the prover instead of a credit | `invariant_conservation`, `testArbiterTimeoutVoids`, `testChallengedPass`, `testClaimFailAppealOverturned`, `testDuplicateSettlementAttempts`, `testForcedEtherKeepsAccounting`, `testGreyEscalationThenPaid`, `testHandlerReachesEveryPath`, `testNormalUnchallengedSettles`, `testRefusalToReceiveDoesNotBlockSettlement`, `testWithdrawReentrancyHitsTheLock` |
| a closed job can be timed out again | `invariant_settledAtMostOnce`, `testDuplicateSettlementAttempts`, `testHandlerReachesEveryPath` |
| BLOBHASH check skipped | `testDeliverRejectsWrongOrMissingBlob`, `testHandlerReachesEveryPath` |
| descriptor not checked against the job layout (H1) | `testLowResolutionTrajectoryRejected` |
| refuted grey report keeps the whole bond (M4) | `testGreyEscalationThenPaid`, `testHandlerReachesEveryPath` |
| attestation not monotone (first settlement wins, M3) | `testAttestationIsMonotone` |

共 9 个缺陷，被抓到 9 个。

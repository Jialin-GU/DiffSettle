// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

import {DiffSettle} from "../src/DiffSettle.sol";
import {SpotCheck} from "../src/SpotCheck.sol";
import {DSBase, ForceSender, Rejecter, ReentrantWithdrawer} from "./DiffSettleBase.sol";
import {Golden} from "./Golden.sol";
import {GoldenV2} from "./GoldenV2.sol";

contract DiffSettleTest is DSBase {
    // =================================================================== golden vectors (Python <-> Solidity)
    function _goldenVh(uint256 leaf) internal pure returns (bytes32[] memory v) {
        uint64[] memory cnt = GoldenV2.vhashCounts();
        bytes32[] memory all = GoldenV2.allVhashes();
        uint256 off;
        for (uint256 i = 1; i < leaf; ++i) {
            off += cnt[i - 1];
        }
        v = new bytes32[](cnt[leaf - 1]);
        for (uint256 b; b < v.length; ++b) {
            v[b] = all[off + b];
        }
    }

    function testGoldenV2LeavesRootProfileSteps() public view {
        bytes32[] memory leaves = GoldenV2.leaves();
        bytes32[] memory desc = GoldenV2.descriptorHashes();
        bytes32[] memory cont = GoldenV2.contentDigests();
        uint64[] memory len = GoldenV2.byteLengths();
        for (uint256 i; i < desc.length; ++i) {
            bytes32[] memory vh = _goldenVh(i + 1);
            require(ds.leafV2(uint32(i + 1), desc[i], cont[i], len[i], vh) == leaves[i + 1], "leafV2 differs from vgen.spec");
            for (uint256 b; b < vh.length; ++b) {
                require(uint8(vh[b][0]) == 1, "KZG version byte");
            }
        }
        require(_goldenVh(GoldenV2.T + 2).length == 2, "multi-blob golden object");
        bytes32[][] memory lv = _levels(leaves);
        require(lv[lv.length - 1][0] == GoldenV2.ROOT, "root differs from vgen.trace.commit_v2");
        require(ds.profileIdOf(GoldenV2.PROFILE_META, GoldenV2.tauPass(), GoldenV2.tauFail()) == GoldenV2.PROFILE_ID, "profile id");
        require(_eq(ds.challengeSteps(GoldenV2.RAND, GoldenV2.ROOT, GoldenV2.T, GoldenV2.K), GoldenV2.steps()), "steps");
        // challengeSteps (bitmask version) is byte-compatible with the v1 pilot rule
        require(_eq(ds.challengeSteps(Golden.RAND, Golden.ROOT, Golden.T, Golden.K), Golden.steps()), "v1 steps");
        require(_eq(ds.challengeSteps(Golden.RAND, Golden.ROOT, 5, 9), Golden.stepsAll()), "v1 k > T");
    }

    function testFuzzChallengeStepsMatchesV1(bytes32 rand, bytes32 r, uint32 t, uint8 k) public {
        t = uint32(1 + uint256(t) % 255);
        k = uint8(1 + uint256(k) % 64);
        SpotCheck v1 = new SpotCheck(1, 1, address(1));
        require(_eq(ds.challengeSteps(rand, r, t, k), v1.challengeSteps(rand, r, t, k)), "same draw as v1");
    }

    function _goldenItem(uint256 leaf, uint256 start, uint256 len, uint256 txIndex, bytes32[][] memory lv)
        internal
        pure
        returns (DiffSettle.Item memory it)
    {
        it.leaf = uint32(leaf);
        it.chunkStart = uint32(start);
        it.chunkLen = uint32(len);
        it.txBlobIndex = uint32(txIndex);
        it.descriptorHash = GoldenV2.descriptorHashes()[leaf - 1];
        it.contentDigest = GoldenV2.contentDigests()[leaf - 1];
        it.byteLength = GoldenV2.byteLengths()[leaf - 1];
        it.vhashes = _goldenVh(leaf);
        it.proof = _proofFrom(lv, leaf);
    }

    /// Full audited lifecycle on the golden trajectory, whose leaves commit to real KZG versioned hashes;
    /// the 2-blob image is split across the two delivery transactions.
    function testGoldenV2AuditedLifecycle() public {
        bytes32 pid = ds.registerProfile(GoldenV2.PROFILE_META, GoldenV2.tauPass(), GoldenV2.tauFail());
        require(pid == GoldenV2.PROFILE_ID, "registered id");
        vm.prank(client);
        uint256 id = ds.postJob{value: P + FEE}(DiffSettle.JobSpec(GoldenV2.JOB_DIGEST, pid, GoldenV2.T, GoldenV2.K,
            GoldenV2.STATE_DESC, GoldenV2.IMAGE_DESC, GoldenV2.STATE_BLOBS, GoldenV2.IMAGE_BLOBS));
        _accept(id, prover);
        bytes32[][] memory lv = _levels(GoldenV2.leaves());
        vm.prank(prover);
        ds.commit(id, GoldenV2.ROOT, GoldenV2.IMAGE_DIGEST, _proofFrom(lv, 0));
        vm.prank(verifier);
        ds.challenge{value: C}(id);
        require(_eq(_reveal(id, GoldenV2.RAND), GoldenV2.steps()), "golden steps on chain");
        uint256[] memory req = _required(id);
        uint256 imageLeaf = uint256(GoldenV2.T) + 2;
        require(req[req.length - 1] == imageLeaf, "image required");
        // tx 1: every state but the last one + the image's first blob; tx 2: the last state + its second blob
        DiffSettle.Item[] memory items = new DiffSettle.Item[](req.length - 1);
        bytes32[] memory hashes = new bytes32[](req.length - 1);
        for (uint256 i; i + 2 < req.length; ++i) {
            items[i] = _goldenItem(req[i], 0, 1, i, lv);
            hashes[i] = items[i].vhashes[0];
        }
        items[req.length - 2] = _goldenItem(imageLeaf, 0, 1, req.length - 2, lv);
        hashes[req.length - 2] = _goldenVh(imageLeaf)[0];
        vm.blobhashes(hashes);
        ds.deliver(id, items);
        require(ds.getJob(id).stage == DiffSettle.Stage.Revealed && ds.partialMask(id, imageLeaf) == 1, "partial");
        DiffSettle.Item[] memory items2 = new DiffSettle.Item[](2);
        items2[0] = _goldenItem(req[req.length - 2], 0, 1, 0, lv);
        items2[1] = _goldenItem(imageLeaf, 1, 1, 1, lv);
        bytes32[] memory hashes2 = new bytes32[](2);
        hashes2[0] = items2[0].vhashes[0];
        hashes2[1] = _goldenVh(imageLeaf)[1];
        vm.blobhashes(hashes2);
        ds.deliver(id, items2);
        require(ds.getJob(id).stage == DiffSettle.Stage.Responded, "complete");
        _pastDeadline(id);
        ds.finalize(id);
        require(ds.getJob(id).outcome == DiffSettle.Outcome.AuditPassed, "audit passed");
        require(ds.attestationOf(GoldenV2.IMAGE_DIGEST, prover).outcome == DiffSettle.Outcome.AuditPassed, "attested");
    }

    // =================================================================== lifecycle paths
    function testNormalUnchallengedSettles() public {
        uint256 id = _committed();
        vm.expectRevert(DiffSettle.TooEarly.selector);
        ds.finalize(id);
        _pastDeadline(id);
        ds.finalize(id);
        DiffSettle.Job memory j = ds.getJob(id);
        require(j.stage == DiffSettle.Stage.Closed && j.outcome == DiffSettle.Outcome.UnauditedSettled, "unaudited");
        require(ds.credit(prover) == P + B, "escrow + bond to prover");
        require(ds.credit(client) == FEE, "unused fee budget back");
        require(ds.attestationOf(IMAGE, prover).outcome == DiffSettle.Outcome.UnauditedSettled, "attestation");
        _solvent();
        uint256 before = prover.balance;
        vm.prank(prover);
        ds.withdraw();
        require(prover.balance == before + P + B && ds.credit(prover) == 0, "withdrawn");
        _solvent();
    }

    function testChallengedPass() public {
        (uint256 id, uint32[] memory steps) = _responded(verifier);
        require(steps.length == K, "k steps");
        // a pass report carries no bond and changes nothing
        require(_report(id, verifier2, uint16(steps[0]), TAU_PASS, 0) == DiffSettle.Verdict.Pass, "pass");
        require(ds.getJob(id).stage == DiffSettle.Stage.Responded, "still open");
        vm.expectRevert(DiffSettle.TooEarly.selector);
        ds.finalize(id);
        _pastDeadline(id);
        ds.finalize(id);
        require(ds.getJob(id).outcome == DiffSettle.Outcome.AuditPassed, "audit passed");
        require(ds.credit(prover) == P + B && ds.credit(verifier) == C && ds.credit(client) == FEE, "split");
        require(ds.attestationOf(IMAGE, prover).outcome == DiffSettle.Outcome.AuditPassed, "attested");
        _solvent();
    }

    function testClaimFailAcceptedSlashes() public {
        (uint256 id, uint32[] memory steps) = _responded(verifier);
        require(_report(id, verifier2, uint16(steps[1]), TAU_FAIL, D) == DiffSettle.Verdict.Fail, "fail");
        require(ds.getJob(id).stage == DiffSettle.Stage.FailClaimed, "appeal window");
        vm.expectRevert(DiffSettle.TooEarly.selector);
        ds.timeout(id);
        _pastDeadline(id);
        vm.prank(prover);
        vm.expectRevert(DiffSettle.TooLate.selector);
        ds.appeal(id);
        ds.timeout(id);
        require(ds.getJob(id).outcome == DiffSettle.Outcome.Slashed, "slashed");
        require(ds.credit(verifier2) == D + BOUNTY, "capped bounty: own bond + fixed bounty");
        require(ds.credit(verifier) == C, "challenger bond back");
        require(ds.credit(client) == P + FEE, "escrow refunded");
        require(ds.credit(treasuryAddr) == B - BOUNTY, "remainder to treasury");
        require(ds.credit(prover) == 0, "nothing to the prover");
        require(ds.attestationOf(IMAGE, prover).outcome == DiffSettle.Outcome.Slashed, "attested slashed");
        _solvent();
    }

    function testClaimFailAppealOverturned() public {
        (uint256 id, uint32[] memory steps) = _responded(verifier);
        _report(id, verifier2, uint16(steps[0]), 9000, D);
        vm.prank(verifier2);
        vm.expectRevert(DiffSettle.NotProver.selector);
        ds.appeal(id);
        vm.prank(prover);
        ds.appeal(id);
        require(ds.getJob(id).stage == DiffSettle.Stage.Escalated, "escalated");
        vm.prank(verifier2);
        vm.expectRevert(DiffSettle.NotArbiter.selector);
        ds.arbitrate(id, _residuals(steps, 10, 99, 0));
        _arbitrate(id, _residuals(steps, TAU_PASS, 99, 0));
        require(ds.getJob(id).outcome == DiffSettle.Outcome.AppealPassed, "appeal passed");
        // the refuted claim forfeits D: it repays the arbiter fee to the client, the rest to the prover
        require(ds.credit(prover) == P + B + D - FEE, "prover paid + forfeited bond");
        require(ds.credit(client) == FEE, "fee budget repaid");
        require(ds.credit(arbiterAddr) == FEE, "arbiter paid once");
        require(ds.credit(verifier2) == 0, "false claim loses its bond");
        require(ds.credit(verifier) == C, "challenger bond back");
        require(ds.attestationOf(IMAGE, prover).outcome == DiffSettle.Outcome.AppealPassed, "attested");
        _solvent();
    }

    function testClaimFailAppealUpheld() public {
        (uint256 id, uint32[] memory steps) = _responded(verifier);
        _report(id, verifier2, uint16(steps[2]), 1e9, D);
        vm.prank(prover);
        ds.appeal(id);
        _arbitrate(id, _residuals(steps, 10, steps[2], TAU_PASS + 1));
        require(ds.getJob(id).outcome == DiffSettle.Outcome.Slashed && ds.getJob(id).claimConfirmed, "slashed");
        require(ds.credit(verifier2) == D + BOUNTY, "confirmed claim earns the bounty");
        require(ds.credit(client) == P + FEE, "escrow + fee back (fee repaid from the slashed bond)");
        require(ds.credit(treasuryAddr) == B - BOUNTY - FEE, "remainder");
        require(ds.credit(arbiterAddr) == FEE, "arbiter");
        _solvent();
    }

    /// M4: a refuted grey report pays the arbiter fee it caused out of its bond.
    function testGreyEscalationThenPaid() public {
        (uint256 id, uint32[] memory steps) = _responded(verifier);
        require(_report(id, verifier2, uint16(steps[0]), TAU_PASS + 1, D) == DiffSettle.Verdict.Grey, "grey");
        DiffSettle.Job memory j = ds.getJob(id);
        require(j.stage == DiffSettle.Stage.Escalated && j.claimVerdict == DiffSettle.Verdict.Grey, "auto escalation");
        // escalation happens once: no further reports or appeals
        vm.prank(verifier);
        vm.expectRevert(DiffSettle.BadStage.selector);
        ds.report{value: D}(id, uint16(steps[1]), TAU_FAIL);
        vm.prank(prover);
        vm.expectRevert(DiffSettle.BadStage.selector);
        ds.appeal(id);
        _arbitrate(id, _residuals(steps, TAU_PASS, 99, 0));
        require(ds.getJob(id).outcome == DiffSettle.Outcome.AppealPassed, "paid after appeal");
        require(ds.credit(prover) == P + B, "prover paid");
        require(ds.credit(verifier2) == D - FEE, "refuted grey report forfeits F");
        require(ds.credit(arbiterAddr) == FEE && ds.credit(client) == FEE, "client's budget repaid");
        _solvent();
    }

    function testGreyEscalationThenSlashed() public {
        (uint256 id, uint32[] memory steps) = _responded(verifier);
        _report(id, verifier2, uint16(steps[1]), TAU_FAIL - 1, D);
        _arbitrate(id, _residuals(steps, TAU_PASS, steps[1], TAU_FAIL - 1));
        require(ds.getJob(id).outcome == DiffSettle.Outcome.Slashed, "decided with tauPass");
        require(ds.credit(verifier2) == D + BOUNTY && ds.credit(client) == P + FEE, "confirmed grey claim");
        _solvent();
    }

    /// The arbiter slashes on another check than the claimed one: the reporter gets its bond, no bounty.
    function testUnconfirmedClaimEarnsNoBounty() public {
        (uint256 id, uint32[] memory steps) = _responded(verifier);
        _report(id, verifier2, uint16(steps[0]), TAU_PASS + 1, D);
        _arbitrate(id, _residuals(steps, TAU_PASS, steps[2], 1e12));
        require(ds.getJob(id).outcome == DiffSettle.Outcome.Slashed && !ds.getJob(id).claimConfirmed, "slashed");
        require(ds.credit(verifier2) == D, "bond back, no bounty");
        require(ds.credit(treasuryAddr) == B - FEE && ds.credit(client) == P + FEE, "bounty stays with the slash");
        _solvent();
    }

    function testArbiterTimeoutVoids() public {
        (uint256 id, uint32[] memory steps) = _responded(verifier);
        _report(id, verifier2, uint16(steps[0]), 2000, D);
        vm.expectRevert(DiffSettle.TooEarly.selector);
        ds.timeout(id);
        _pastDeadline(id);
        vm.prank(arbiterAddr);
        vm.expectRevert(DiffSettle.TooLate.selector);
        ds.arbitrate(id, _residuals(steps, 0, 99, 0));
        ds.timeout(id);
        require(ds.getJob(id).outcome == DiffSettle.Outcome.Voided, "voided");
        require(ds.credit(prover) == B && ds.credit(verifier) == C && ds.credit(verifier2) == D, "deposits back");
        require(ds.credit(client) == P + FEE && ds.credit(arbiterAddr) == 0, "client refunded, arbiter unpaid");
        require(ds.attestationOf(IMAGE, prover).outcome == DiffSettle.Outcome.Voided, "attested void");
        _solvent();
    }

    function testResponseTimeoutSlashes() public {
        uint256 id = _committed();
        _challenge(id, verifier);
        vm.expectRevert(DiffSettle.TooEarly.selector);
        ds.timeout(id);
        _pastDeadline(id);
        ds.timeout(id);
        require(ds.getJob(id).outcome == DiffSettle.Outcome.Slashed, "slashed");
        require(ds.credit(verifier) == C + BOUNTY, "challenger: own bond + bounty");
        require(ds.credit(client) == P + FEE && ds.credit(treasuryAddr) == B - BOUNTY, "rest");
        _solvent();
    }

    /// Revealing is part of the prover's response: an unrevealed challenge slashes the prover.
    function testUnrevealedChallengeSlashes() public {
        uint256 id = _committed();
        vm.prank(verifier);
        ds.challenge{value: C}(id);
        uint256 cb = ds.getJob(id).challengeBlock;
        vm.roll(cb + 2);
        vm.expectRevert(DiffSettle.TooEarly.selector);
        ds.reveal(id); // the randomness block does not exist yet
        vm.prank(prover);
        vm.expectRevert(DiffSettle.BadStage.selector);
        ds.deliver(id, new DiffSettle.Item[](0)); // no evidence before the draw
        _pastDeadline(id);
        vm.setBlockhash(cb + 2, RAND);
        vm.expectRevert(DiffSettle.TooLate.selector);
        ds.reveal(id);
        ds.timeout(id);
        require(ds.getJob(id).outcome == DiffSettle.Outcome.Slashed && ds.credit(verifier) == C + BOUNTY, "slashed");
    }

    /// M2: the draw comes from a block after the challenge; the commit-time block hash is irrelevant.
    function testDrawIsFixedAfterTheChallenge() public {
        uint256 id = _committed();
        uint256 cm = ds.getJob(id).commitBlock;
        vm.roll(cm + 5);
        vm.setBlockhash(cm + 2, keccak256("known before the challenge"));
        vm.prank(alias_);
        ds.challenge{value: C}(id);
        uint32[] memory steps = _reveal(id, RAND);
        require(_eq(steps, ds.challengeSteps(RAND, root, T, K)), "steps from blockhash(challengeBlock + 2)");
        DiffSettle.Job memory j = ds.getJob(id);
        require(j.challengeBlock == cm + 5 && j.rand == RAND, "randomness after the challenge");
        uint256 req = (uint256(1) << 1) | (uint256(1) << (T + 1)) | (uint256(1) << (T + 2));
        for (uint256 i; i < steps.length; ++i) {
            req |= (uint256(1) << steps[i]) | (uint256(1) << (steps[i] + 1));
        }
        require(j.requiredMask == req && j.stage == DiffSettle.Stage.Revealed, "required leaves");
        require(j.deadline == block.number + 10, "response window starts at the reveal");
    }

    function testPartialDeliveryCannotCloseAndTimesOut() public {
        uint256 id = _committed();
        _challenge(id, verifier);
        uint256[] memory req = _required(id);
        uint256[] memory states = new uint256[](req.length - 1);
        for (uint256 i; i + 1 < req.length; ++i) {
            states[i] = req[i];
        }
        _deliver(id, states);
        uint256 imageLeaf = uint256(T) + 2;
        DiffSettle.Item[] memory items = new DiffSettle.Item[](1);
        items[0] = _item(imageLeaf, 0, 6, 0);
        bytes32[] memory h = new bytes32[](6);
        for (uint256 b; b < 6; ++b) {
            h[b] = vhOf[imageLeaf][b];
        }
        vm.blobhashes(h);
        ds.deliver(id, items);
        require(ds.partialMask(id, imageLeaf) == 0x3f, "6 of 8 image blobs recorded");
        require(ds.getJob(id).stage == DiffSettle.Stage.Revealed, "not complete");
        vm.expectRevert(DiffSettle.BadStage.selector);
        ds.finalize(id);
        vm.expectRevert(DiffSettle.BadStage.selector);
        _report(id, verifier, 0, 0, 0);
        _pastDeadline(id);
        items[0] = _item(imageLeaf, 6, 2, 0);
        h = new bytes32[](2);
        h[0] = vhOf[imageLeaf][6];
        h[1] = vhOf[imageLeaf][7];
        vm.blobhashes(h);
        vm.expectRevert(DiffSettle.TooLate.selector);
        ds.deliver(id, items);
        ds.timeout(id);
        require(ds.getJob(id).outcome == DiffSettle.Outcome.Slashed, "missing evidence => slashed");
        _solvent();
    }

    function testMultiTxDeliveryOfLargeObject() public {
        uint256 id = _committed();
        _challenge(id, verifier);
        uint256 txs = _deliverAll(id);
        uint256 blobs = _required(id).length - 1 + IMAGE_BLOBS;
        require(txs == (blobs + 5) / 6 && txs >= 2, "6 blobs per transaction");
        require(ds.getJob(id).stage == DiffSettle.Stage.Responded, "complete across transactions");
    }

    function testDuplicateSettlementAttempts() public {
        uint256 id = _committed();
        _pastDeadline(id);
        ds.finalize(id);
        vm.expectRevert(DiffSettle.BadStage.selector);
        ds.finalize(id);
        vm.expectRevert(DiffSettle.BadStage.selector);
        ds.timeout(id);
        vm.prank(verifier);
        vm.expectRevert(DiffSettle.BadStage.selector);
        ds.challenge{value: C}(id);
        vm.prank(arbiterAddr);
        vm.expectRevert(DiffSettle.BadStage.selector);
        ds.arbitrate(id, new uint64[](0));
        vm.prank(prover);
        ds.withdraw();
        vm.prank(prover);
        vm.expectRevert(DiffSettle.NothingToWithdraw.selector);
        ds.withdraw();
        (uint256 id2, uint32[] memory steps) = _responded(verifier);
        _report(id2, verifier, uint16(steps[0]), TAU_FAIL, D);
        _pastDeadline(id2);
        ds.timeout(id2);
        vm.expectRevert(DiffSettle.BadStage.selector);
        ds.timeout(id2);
        vm.prank(prover);
        vm.expectRevert(DiffSettle.BadStage.selector);
        ds.appeal(id2);
        _solvent();
    }

    function testRefusalToReceiveDoesNotBlockSettlement() public {
        Rejecter rej = new Rejecter();
        vm.deal(address(rej), 10 ether);
        uint256 id = _post();
        _accept(id, address(rej));
        _commit(id, address(rej));
        _challenge(id, verifier);
        _deliver(id, _required(id));
        _pastDeadline(id);
        ds.finalize(id);
        require(ds.credit(address(rej)) == P + B && ds.credit(verifier) == C, "credited despite reverting receive");
        vm.prank(verifier);
        ds.withdraw();
        vm.prank(address(rej));
        vm.expectRevert(DiffSettle.TransferFailed.selector);
        ds.withdraw();
        require(ds.credit(address(rej)) == P + B, "failed withdrawal keeps the credit");
        address sink = address(0x5111C);
        vm.prank(address(rej));
        ds.withdrawTo(payable(sink));
        require(sink.balance == P + B && ds.credit(address(rej)) == 0, "withdrawTo another address");
        _solvent();
    }

    /// T4: the re-entrant call is stopped by the transient lock (Reentrancy), not merely by the
    /// zeroed credit (NothingToWithdraw).
    function testWithdrawReentrancyHitsTheLock() public {
        ReentrantWithdrawer r = new ReentrantWithdrawer(ds);
        vm.deal(address(r), 10 ether);
        uint256 id = _post();
        _accept(id, address(r));
        _commit(id, address(r));
        _pastDeadline(id);
        ds.finalize(id);
        uint256 before = address(ds).balance;
        r.pull();
        require(r.hits() == 1 && address(r).balance == 10 ether - B + P + B, "paid once");
        require(keccak256(r.reentryError()) == keccak256(abi.encodeWithSelector(DiffSettle.Reentrancy.selector)),
            "transient lock");
        require(address(ds).balance == before - P - B, "no extra outflow");
        _solvent();
    }

    /// L6: force-sent ETH (SELFDESTRUCT) makes balance > liabilities and changes nothing else.
    function testForcedEtherKeepsAccounting() public {
        uint256 id = _committed();
        new ForceSender{value: 3 ether}(payable(address(ds)));
        require(address(ds).balance == ds.totalLiabilities() + 3 ether, "balance >= liabilities");
        _pastDeadline(id);
        ds.finalize(id);
        vm.prank(prover);
        ds.withdraw();
        vm.prank(client);
        ds.withdraw();
        require(ds.totalLiabilities() == 0 && address(ds).balance == 3 ether, "forced ETH is never owed");
    }

    /// A14: the prover challenges itself from a related address and abandons the job.
    function testSelfChallengeByRelatedAddressIsUnprofitable() public {
        uint256 coalitionBefore = prover.balance + alias_.balance;
        uint256 id = _committed();
        _challenge(id, alias_);
        _pastDeadline(id);
        ds.timeout(id);
        vm.prank(alias_);
        ds.withdraw();
        vm.prank(client);
        ds.withdraw();
        uint256 coalitionAfter = prover.balance + alias_.balance + ds.credit(prover) + ds.credit(alias_);
        require(coalitionBefore - coalitionAfter == B - BOUNTY, "coalition loses B - bounty");
        require(client.balance == 100 ether, "client fully refunded (escrow + fee)");
        require(ds.credit(treasuryAddr) == B - BOUNTY, "the rest leaves the coalition");
        _solvent();
    }

    /// A sacrificial fail claim by the prover's alias cannot shield a cheated step: the arbiter
    /// re-checks every challenged check and the prover is slashed on the real fault.
    function testAliasSacrificialClaimCannotShieldCheat() public {
        (uint256 id, uint32[] memory steps) = _responded(verifier);
        _report(id, alias_, 0, 1, D); // false fail claim on the x_T check
        vm.prank(verifier2);
        vm.expectRevert(DiffSettle.BadStage.selector);
        ds.report{value: D}(id, uint16(steps[0]), 1e12); // the slot is taken...
        vm.prank(prover);
        ds.appeal(id);
        _arbitrate(id, _residuals(steps, 10, steps[0], 1e12)); // ...but the arbiter checks every step
        require(ds.getJob(id).outcome == DiffSettle.Outcome.Slashed, "cheat caught");
        uint256 coalitionGain = ds.credit(prover) + ds.credit(alias_);
        require(coalitionGain == D, "unconfirmed claim: bond back only; the coalition loses B");
        _solvent();
    }

    function testExitsOfEarlyStages() public {
        uint256 id = _post();
        vm.prank(verifier);
        vm.expectRevert(DiffSettle.NotClient.selector);
        ds.cancel(id);
        vm.prank(client);
        ds.cancel(id);
        require(ds.getJob(id).outcome == DiffSettle.Outcome.Cancelled && ds.credit(client) == P + FEE, "cancelled");
        uint256 id2 = _post();
        vm.expectRevert(DiffSettle.TooEarly.selector);
        ds.timeout(id2);
        _pastDeadline(id2);
        vm.prank(prover);
        vm.expectRevert(DiffSettle.TooLate.selector);
        ds.accept{value: B}(id2);
        ds.timeout(id2);
        require(ds.getJob(id2).outcome == DiffSettle.Outcome.Cancelled, "expired");
        uint256 id3 = _post();
        _accept(id3, prover);
        _pastDeadline(id3);
        bytes32[] memory p0 = _proof(0);
        vm.prank(prover);
        vm.expectRevert(DiffSettle.TooLate.selector);
        ds.commit(id3, root, IMAGE, p0);
        ds.timeout(id3);
        require(ds.getJob(id3).outcome == DiffSettle.Outcome.Slashed, "no commitment");
        require(ds.credit(treasuryAddr) == B && ds.credit(client) == 2 * (P + FEE) + P + FEE, "split");
        require(ds.attestationOf(IMAGE, prover).outcome == DiffSettle.Outcome.None, "nothing attested");
        _solvent();
    }

    // =================================================================== commit / post checks
    function testCommitChecks() public {
        uint256 id = _post();
        _accept(id, prover);
        bytes32[] memory p0 = _proof(0);
        bytes32[] memory p1 = _proof(1);
        vm.prank(alias_);
        vm.expectRevert(DiffSettle.NotProver.selector);
        ds.commit(id, root, IMAGE, p0);
        vm.prank(prover);
        vm.expectRevert(abi.encodeWithSelector(DiffSettle.BadProof.selector, uint256(0)));
        ds.commit(id, root, IMAGE, p1); // proof does not open the job digest (A13)
        vm.prank(prover);
        vm.expectRevert(DiffSettle.BadParams.selector);
        ds.commit(id, root, bytes32(0), p0);
        uint256 id2 = _post();
        vm.prank(prover);
        vm.expectRevert(DiffSettle.BadValue.selector);
        ds.accept{value: B - 1}(id2);
    }

    function testPostJobChecksLayoutAndK() public {
        DiffSettle.JobSpec memory s = spec();
        s.stateBlobs = 65; // > MAX_OBJECT_BLOBS
        vm.prank(client);
        vm.expectRevert(DiffSettle.BadParams.selector);
        ds.postJob{value: P + FEE}(s);
        s = spec();
        s.imageBlobs = 0;
        vm.prank(client);
        vm.expectRevert(DiffSettle.BadParams.selector);
        ds.postJob{value: P + FEE}(s);
        s = spec();
        s.stateDesc = bytes32(0);
        vm.prank(client);
        vm.expectRevert(DiffSettle.BadParams.selector);
        ds.postJob{value: P + FEE}(s);
        s = spec();
        s.k = 65; // > MAX_K
        vm.prank(client);
        vm.expectRevert(DiffSettle.BadParams.selector);
        ds.postJob{value: P + FEE}(s);
    }

    // =================================================================== blob evidence checks
    function _challenged() internal returns (uint256 id, uint256 leaf) {
        id = _committed();
        _challenge(id, verifier);
        leaf = _required(id)[0];
    }

    function _one(DiffSettle.Item memory it) internal pure returns (DiffSettle.Item[] memory items) {
        items = new DiffSettle.Item[](1);
        items[0] = it;
    }

    function _hashes(bytes32 a) internal pure returns (bytes32[] memory h) {
        h = new bytes32[](1);
        h[0] = a;
    }

    // (items are built before expectRevert: the sha256 precompile calls of the helpers would
    //  otherwise count as "the next call")
    function testDeliverRejectsWrongOrMissingBlob() public {
        (uint256 id, uint256 leaf) = _challenged();
        DiffSettle.Item[] memory ok = _one(_item(leaf, 0, 1, 0));
        DiffSettle.Item[] memory pastEnd = _one(_item(leaf, 0, 1, 1));
        vm.blobhashes(_hashes(keccak256("another blob")));
        vm.expectRevert(abi.encodeWithSelector(DiffSettle.BlobMismatch.selector, leaf, uint256(0)));
        ds.deliver(id, ok);
        // digest-only response: the right hash in calldata but no blob in the transaction
        vm.blobhashes(new bytes32[](0));
        vm.expectRevert(abi.encodeWithSelector(DiffSettle.BlobMismatch.selector, leaf, uint256(0)));
        ds.deliver(id, ok);
        // blob present but the item points past the end of the transaction's blob list
        vm.blobhashes(_hashes(vhOf[leaf][0]));
        vm.expectRevert(abi.encodeWithSelector(DiffSettle.BlobMismatch.selector, leaf, uint256(0)));
        ds.deliver(id, pastEnd);
        ds.deliver(id, ok);
        require((ds.getJob(id).deliveredMask >> leaf) & 1 == 1, "delivered");
        // L2: a repeated item for a complete object is skipped, the rest of the transaction still counts
        uint256 other = _required(id)[1];
        DiffSettle.Item[] memory two = new DiffSettle.Item[](2);
        two[0] = _item(leaf, 0, 1, 0);
        two[1] = _item(other, 0, 1, 1);
        bytes32[] memory h2 = new bytes32[](2);
        h2[0] = vhOf[leaf][0];
        h2[1] = vhOf[other][0];
        vm.blobhashes(h2);
        ds.deliver(id, two);
        require((ds.getJob(id).deliveredMask >> other) & 1 == 1, "second item counted");
    }

    function testDeliverRejectsForgedLeafFields() public {
        (uint256 id, uint256 leaf) = _challenged();
        vm.blobhashes(_hashes(vhOf[leaf][0]));
        DiffSettle.Item memory it = _item(leaf, 0, 1, 0);
        it.contentDigest = keccak256("swapped state");
        vm.expectRevert(abi.encodeWithSelector(DiffSettle.BadProof.selector, leaf));
        ds.deliver(id, _one(it));
        it = _item(leaf, 0, 1, 0);
        it.byteLength = 1;
        vm.expectRevert(abi.encodeWithSelector(DiffSettle.BadProof.selector, leaf));
        ds.deliver(id, _one(it));
        it = _item(leaf, 0, 1, 0);
        it.vhashes = _hashes(keccak256("other blob list"));
        vm.blobhashes(it.vhashes);
        vm.expectRevert(abi.encodeWithSelector(DiffSettle.BadProof.selector, leaf));
        ds.deliver(id, _one(it));
        // A12: a correct opening of one leaf presented at another position
        uint256 other = _required(id)[1];
        it = _item(leaf, 0, 1, 0);
        it.leaf = uint32(other);
        vm.blobhashes(_hashes(vhOf[leaf][0]));
        vm.expectRevert(abi.encodeWithSelector(DiffSettle.BadProof.selector, other));
        ds.deliver(id, _one(it));
    }

    /// H1: a prover that generated a cheaper, lower-resolution trajectory (internally consistent,
    /// job 1x4x64x64, delivered 1x4x32x32) cannot deliver it, and is slashed at the deadline.
    function testLowResolutionTrajectoryRejected() public {
        bytes32 lowDesc = keccak256("latent|float32|1,4,32,32|simple31-v1");
        uint256 n = uint256(T) + 3;
        bytes32[] memory d = new bytes32[](n);
        d[0] = JOB;
        for (uint256 leaf = 1; leaf < n; ++leaf) {
            bytes32 desc = leaf == n - 1 ? IMAGE_DESC : lowDesc;
            d[leaf] = ds.leafV2(uint32(leaf), desc, contentOf(leaf), 16384, vhOf[leaf]);
        }
        bytes32[][] memory lv = _levels(d);
        uint256 id = _post();
        _accept(id, prover);
        vm.prank(prover);
        ds.commit(id, lv[lv.length - 1][0], IMAGE, _proofFrom(lv, 0)); // commit cannot see the layout
        _challenge(id, verifier);
        uint256 leaf1 = _required(id)[0];
        DiffSettle.Item memory it = _item(leaf1, 0, 1, 0);
        it.descriptorHash = lowDesc;
        it.byteLength = 16384;
        it.proof = _proofFrom(lv, leaf1);
        DiffSettle.Item[] memory items = _one(it);
        vm.blobhashes(_hashes(vhOf[leaf1][0]));
        vm.expectRevert(abi.encodeWithSelector(DiffSettle.BadDescriptor.selector, leaf1));
        ds.deliver(id, items);
        // a state with the right descriptor but another blob count is rejected too
        DiffSettle.Item memory it2 = _item(leaf1, 0, 1, 0);
        bytes32[] memory twoVh = new bytes32[](2);
        twoVh[0] = vhOf[leaf1][0];
        twoVh[1] = keccak256("extra");
        it2.vhashes = twoVh;
        items = _one(it2);
        vm.expectRevert(abi.encodeWithSelector(DiffSettle.BadChunk.selector, leaf1));
        ds.deliver(id, items);
        _pastDeadline(id);
        ds.timeout(id);
        require(ds.getJob(id).outcome == DiffSettle.Outcome.Slashed, "low-resolution cheat slashed");
    }

    function testDeliverRejectsUnrequestedLeafAndBadChunk() public {
        uint256 id = _committed();
        vm.prank(verifier);
        ds.challenge{value: C}(id);
        // pick a draw that leaves some state unrequested
        bytes32 rand = RAND;
        for (uint256 i; ; ++i) {
            rand = keccak256(abi.encode(RAND, i));
            uint32[] memory st = ds.challengeSteps(rand, root, T, K);
            uint256 m = (uint256(1) << 1) | (uint256(1) << (T + 1)) | (uint256(1) << (T + 2));
            for (uint256 q; q < st.length; ++q) {
                m |= (uint256(1) << st[q]) | (uint256(1) << (st[q] + 1));
            }
            if (m != ((uint256(1) << (T + 3)) - 2)) break;
        }
        _reveal(id, rand);
        uint256 mask = ds.getJob(id).requiredMask;
        uint256 notReq = 2;
        while ((mask >> notReq) & 1 == 1) notReq++;
        require(notReq <= T + 1, "fixture has an unrequested state");
        uint256 imageLeaf = uint256(T) + 2;
        DiffSettle.Item[] memory unrequested = _one(_item(notReq, 0, 1, 0));
        DiffSettle.Item[] memory jobLeaf = _one(_item(0, 0, 1, 0));
        DiffSettle.Item[] memory overflow = _one(_item(imageLeaf, 7, 2, 0));
        DiffSettle.Item[] memory empty = _one(_item(imageLeaf, 0, 0, 0));
        vm.blobhashes(_hashes(vhOf[notReq][0]));
        vm.expectRevert(abi.encodeWithSelector(DiffSettle.NotRequired.selector, notReq));
        ds.deliver(id, unrequested);
        vm.expectRevert(abi.encodeWithSelector(DiffSettle.NotRequired.selector, uint256(0)));
        ds.deliver(id, jobLeaf);
        vm.expectRevert(abi.encodeWithSelector(DiffSettle.BadChunk.selector, imageLeaf));
        ds.deliver(id, overflow);
        vm.expectRevert(abi.encodeWithSelector(DiffSettle.BadChunk.selector, imageLeaf));
        ds.deliver(id, empty);
    }

    function testImageLeafMustMatchCommittedDigest() public {
        uint256 id = _post();
        _accept(id, prover);
        bytes32[] memory p0 = _proof(0);
        vm.prank(prover);
        ds.commit(id, root, keccak256("a different image"), p0);
        _challenge(id, verifier);
        uint256 imageLeaf = uint256(T) + 2;
        bytes32[] memory h = new bytes32[](6);
        for (uint256 b; b < 6; ++b) {
            h[b] = vhOf[imageLeaf][b];
        }
        DiffSettle.Item[] memory items = _one(_item(imageLeaf, 0, 6, 0));
        vm.blobhashes(h);
        vm.expectRevert(DiffSettle.ImageMismatch.selector);
        ds.deliver(id, items);
    }

    // =================================================================== reports
    function testReportClassificationBoundaries() public {
        (uint256 id, uint32[] memory steps) = _responded(verifier);
        require(_report(id, verifier2, uint16(steps[0]), TAU_PASS, 0) == DiffSettle.Verdict.Pass, "== tauPass passes");
        require(_report(id, verifier2, 0, 0, 0) == DiffSettle.Verdict.Pass, "x_T exact");
        require(_report(id, verifier2, uint16(T + 1), TAU_IMG_PASS, 0) == DiffSettle.Verdict.Pass, "image");
        vm.prank(verifier2);
        vm.expectRevert(DiffSettle.BadValue.selector);
        ds.report{value: D}(id, uint16(steps[0]), TAU_PASS);
        vm.prank(verifier2);
        vm.expectRevert(DiffSettle.BadValue.selector);
        ds.report{value: 0}(id, uint16(steps[0]), TAU_FAIL);
        uint16 unchallenged = 1;
        while ((ds.getJob(id).stepMask >> unchallenged) & 1 == 1) unchallenged++;
        vm.prank(verifier2);
        vm.expectRevert(abi.encodeWithSelector(DiffSettle.NotChallenged.selector, uint256(unchallenged)));
        ds.report{value: D}(id, unchallenged, TAU_FAIL);
        vm.prank(verifier2);
        vm.expectRevert(abi.encodeWithSelector(DiffSettle.NotChallenged.selector, uint256(T + 2)));
        ds.report{value: D}(id, uint16(T + 2), TAU_FAIL);
        require(_report(id, verifier2, uint16(steps[1]), TAU_FAIL, D) == DiffSettle.Verdict.Fail, "== tauFail fails");
        (uint256 id2, uint32[] memory s2) = _responded(verifier);
        require(_report(id2, verifier2, 0, 1, D) == DiffSettle.Verdict.Fail, "x_T has no grey zone");
        (uint256 id3,) = _responded(verifier);
        require(_report(id3, verifier2, uint16(s2[0]), TAU_FAIL - 1, D) == DiffSettle.Verdict.Grey, "grey band");
        _pastDeadline(id3);
        ds.timeout(id3);
        (uint256 id4,) = _responded(verifier);
        _pastDeadline(id4);
        vm.prank(verifier2);
        vm.expectRevert(DiffSettle.TooLate.selector);
        ds.report{value: D}(id4, 0, 1);
        _solvent();
    }

    function testArbitrateNeedsEveryCheck() public {
        (uint256 id, uint32[] memory steps) = _responded(verifier);
        _report(id, verifier2, uint16(steps[0]), 3000, D);
        uint64[] memory r = _residuals(steps, 0, 99, 0);
        uint64[] memory short = new uint64[](r.length - 1);
        vm.prank(arbiterAddr);
        vm.expectRevert(DiffSettle.BadResiduals.selector);
        ds.arbitrate(id, short);
        uint64[] memory long = new uint64[](r.length + 1);
        vm.prank(arbiterAddr);
        vm.expectRevert(DiffSettle.BadResiduals.selector);
        ds.arbitrate(id, long);
        _arbitrate(id, r);
        require(ds.getJob(id).outcome == DiffSettle.Outcome.AppealPassed, "decided");
    }

    // =================================================================== attestation (M3)
    function testAttestationIsMonotone() public {
        // a throwaway job of the same prover and image settles unaudited first ...
        uint256 id = _committed();
        _pastDeadline(id);
        ds.finalize(id);
        require(ds.attestationOf(IMAGE, prover).outcome == DiffSettle.Outcome.UnauditedSettled, "unaudited");
        // ... a voided job does not change it, an audited pass upgrades it ...
        (uint256 v,) = _responded(verifier);
        _report(v, verifier2, 0, 1, D);
        vm.prank(prover);
        ds.appeal(v);
        _pastDeadline(v);
        ds.timeout(v);
        require(ds.attestationOf(IMAGE, prover).outcome == DiffSettle.Outcome.UnauditedSettled, "void is no upgrade");
        (uint256 a,) = _responded(verifier);
        _pastDeadline(a);
        ds.finalize(a);
        DiffSettle.Attestation memory at = ds.attestationOf(IMAGE, prover);
        require(at.outcome == DiffSettle.Outcome.AuditPassed && at.jobId == a, "audited overrides unaudited");
        // ... a later unaudited settlement cannot downgrade it, and a later slash overrides everything
        uint256 u = _committed();
        _pastDeadline(u);
        ds.finalize(u);
        require(ds.attestationOf(IMAGE, prover).outcome == DiffSettle.Outcome.AuditPassed, "no downgrade");
        uint256 sl = _committed();
        _challenge(sl, verifier);
        _pastDeadline(sl);
        ds.timeout(sl);
        at = ds.attestationOf(IMAGE, prover);
        require(at.outcome == DiffSettle.Outcome.Slashed && at.jobId == sl, "slash overrides");
        uint256 later = _committed();
        _pastDeadline(later);
        ds.finalize(later);
        require(ds.attestationOf(IMAGE, prover).outcome == DiffSettle.Outcome.Slashed, "slash is final");
        require(ds.attestationOf(IMAGE, alias_).outcome == DiffSettle.Outcome.None, "other provers untouched");
    }

    // =================================================================== configuration and profiles
    function testConstructorEnforcesRetentionBountyAndFees() public {
        DiffSettle.Config memory c = cfg();
        c.bounty = c.minProverBond;
        vm.expectRevert(DiffSettle.BadConfig.selector);
        new DiffSettle(c);
        c = cfg();
        c.bounty = c.minProverBond - c.arbiterFee + 1; // what is left after the bounty cannot repay F
        vm.expectRevert(DiffSettle.BadConfig.selector);
        new DiffSettle(c);
        c = cfg();
        c.disputeBond = c.arbiterFee - 1; // a refuted claim could not repay F
        vm.expectRevert(DiffSettle.BadConfig.selector);
        new DiffSettle(c);
        c = cfg();
        c.retentionMargin = 13107; // below MIN_RETENTION_MARGIN
        vm.expectRevert(DiffSettle.BadConfig.selector);
        new DiffSettle(c);
        c = cfg();
        c.responseWindow = 7200;
        c.disputeWindow = 21600;
        c.appealWindow = 7200;
        c.arbiterWindow = 21600;
        new DiffSettle(c); // 8.3 days of windows + 10% margin fit in the 18.2-day retention window
        c.arbiterWindow = 131072;
        vm.expectRevert(DiffSettle.BadConfig.selector);
        new DiffSettle(c);
        c = cfg();
        c.revealWindow = 254;
        vm.expectRevert(DiffSettle.BadConfig.selector);
        new DiffSettle(c);
        c = cfg();
        c.treasury = address(0);
        vm.expectRevert(DiffSettle.BadConfig.selector);
        new DiffSettle(c);
    }

    function testProfileRegistry() public {
        uint64[] memory a = new uint64[](4);
        uint64[] memory b = new uint64[](4);
        a[1] = 5;
        b[1] = 4;
        vm.expectRevert(DiffSettle.BadParams.selector);
        ds.registerProfile(bytes32(0), a, b);
        vm.expectRevert(DiffSettle.BadParams.selector);
        ds.registerProfile(bytes32(0), a, new uint64[](3));
        b[1] = 5;
        bytes32 pid = ds.registerProfile(bytes32(0), a, b);
        require(ds.registerProfile(bytes32(0), a, b) == pid, "idempotent");
        (uint64[] memory tp, uint64[] memory tf) = ds.profile(pid);
        require(tp.length == 4 && tf[1] == 5, "stored");
        DiffSettle.JobSpec memory s = spec();
        s.profileId = pid; // must have T + 2 entries
        vm.prank(client);
        vm.expectRevert(DiffSettle.UnknownProfile.selector);
        ds.postJob{value: P + FEE}(s);
        s.profileId = keccak256("unregistered");
        vm.prank(client);
        vm.expectRevert(DiffSettle.UnknownProfile.selector);
        ds.postJob{value: P + FEE}(s);
        s = spec();
        vm.prank(client);
        vm.expectRevert(DiffSettle.BadValue.selector);
        ds.postJob{value: FEE}(s); // escrow must be positive
    }

    // =================================================================== gas at the largest job (L1)
    function testGasAtMaxStepsAndK() public {
        uint32 tMax = 250;
        uint8 kMax = 64;
        uint64[] memory tp = new uint64[](tMax + 2);
        uint64[] memory tf = new uint64[](tMax + 2);
        for (uint256 i = 1; i <= tMax + 1; ++i) {
            tp[i] = 1000;
            tf[i] = 5000;
        }
        bytes32 pid = ds.registerProfile(bytes32("max"), tp, tf);
        bytes32[] memory d = new bytes32[](uint256(tMax) + 3);
        for (uint256 i; i < d.length; ++i) {
            d[i] = sha256(abi.encodePacked("max-leaf", i));
        }
        bytes32[][] memory lv = _levels(d);
        vm.prank(client);
        uint256 id = ds.postJob{value: P + FEE}(DiffSettle.JobSpec(d[0], pid, tMax, kMax, STATE_DESC, IMAGE_DESC, 3, 25));
        _accept(id, prover);
        vm.prank(prover);
        ds.commit(id, lv[lv.length - 1][0], IMAGE, _proofFrom(lv, 0));
        vm.prank(verifier);
        ds.challenge{value: C}(id);
        uint256 cb = ds.getJob(id).challengeBlock;
        vm.roll(cb + 3);
        vm.setBlockhash(cb + 2, RAND);
        uint256 g0 = gasleft();
        uint32[] memory steps = ds.reveal(id);
        uint256 revealGas = g0 - gasleft();
        require(steps.length == kMax, "k steps");
        require(revealGas < 1_500_000, "reveal far below the 16.78M per-tx cap");
        g0 = gasleft();
        ds.challengeSteps(RAND, bytes32(0), 250, 250); // every step: worst-case duplicate rate
        require(g0 - gasleft() < 3_000_000, "full draw bounded");
        emit log_named_uint("reveal gas at T = 250, k = 64", revealGas);
    }

    event log_named_uint(string key, uint256 val);
}

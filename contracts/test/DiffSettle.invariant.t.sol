// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

import {DiffSettle} from "../src/DiffSettle.sol";
import {Cheats, DSBase, ForceSender, Rejecter} from "./DiffSettleBase.sol";

/// Drives DiffSettle through random interleavings of every action, with honest, cheating, rejecting
/// and colluding parties, and records ghost facts that the invariants below check.
contract DSHandler is DSBase {
    Rejecter internal rej; // a prover whose receive() reverts
    address[] internal provers;
    address[] internal reporters;
    address[] public actors; // every address that can hold a credit
    uint256[] internal ids;

    // ghost state
    uint256 public deposited;
    uint256 public withdrawn;
    uint256 public forced; // ETH force-sent with SELFDESTRUCT
    bool public exitFailed;
    bool public closedWithoutEvidence;
    bool public coalitionProfited;
    bool public roleViolation;
    bool public splitMismatch;
    bool public outcomeChanged;
    bool public doubleSettle;
    bool public badDeliveryAccepted;
    mapping(uint256 => uint256) public settleCount;
    mapping(uint256 => DiffSettle.Outcome) public outcomeOf;
    mapping(uint256 => int256) internal coalitionNet; // prover + alias: credits minus deposits, per job
    mapping(bytes32 => uint256) public calls;
    mapping(uint256 => uint256) public outcomeCount; // by uint(Outcome)
    uint256 public aliasSlashes; // slashed jobs of `prover` where its alias was the challenger or claimant

    // expected-split kinds
    uint8 internal constant K_REFUND = 1;
    uint8 internal constant K_NOCOMMIT = 2;
    uint8 internal constant K_UNAUDITED = 3;
    uint8 internal constant K_AUDITED = 4;
    uint8 internal constant K_NOEVIDENCE = 5;
    uint8 internal constant K_UNAPPEALED = 6;
    uint8 internal constant K_ARB_PASS = 7;
    uint8 internal constant K_ARB_FAIL = 8;
    uint8 internal constant K_VOID = 9;

    constructor() {
        setUp();
        rej = new Rejecter();
        vm.deal(address(rej), 100 ether);
        provers.push(prover);
        provers.push(address(rej));
        reporters.push(verifier);
        reporters.push(verifier2);
        reporters.push(alias_);
        actors.push(client);
        actors.push(prover);
        actors.push(address(rej));
        actors.push(alias_);
        actors.push(verifier);
        actors.push(verifier2);
        actors.push(arbiterAddr);
        actors.push(treasuryAddr);
    }

    function dsAddr() external view returns (DiffSettle) {
        return ds;
    }

    function jobCount() external view returns (uint256) {
        return ids.length;
    }

    function actorCount() external view returns (uint256) {
        return actors.length;
    }

    // ------------------------------------------------------------------ helpers
    function _pick(uint256 seed) internal view returns (bool ok, uint256 id) {
        if (ids.length == 0) return (false, 0);
        return (true, ids[seed % ids.length]);
    }

    function _coalition() internal view returns (uint256) {
        return ds.credit(prover) + ds.credit(alias_);
    }

    function _creditsSnapshot() internal view returns (uint256[] memory s) {
        s = new uint256[](actors.length);
        for (uint256 i; i < actors.length; ++i) {
            s[i] = ds.credit(actors[i]);
        }
    }

    function _kindOf(DiffSettle.Stage st, bool viaFinalize) internal pure returns (uint8) {
        if (viaFinalize) return st == DiffSettle.Stage.Committed ? K_UNAUDITED : K_AUDITED;
        if (st == DiffSettle.Stage.Posted) return K_REFUND;
        if (st == DiffSettle.Stage.Accepted) return K_NOCOMMIT;
        if (st == DiffSettle.Stage.Challenged || st == DiffSettle.Stage.Revealed) return K_NOEVIDENCE;
        if (st == DiffSettle.Stage.FailClaimed) return K_UNAPPEALED;
        return K_VOID;
    }

    /// The split of docs/CHAIN_DESIGN.md section 6, recomputed independently from the job before the call.
    function _expected(DiffSettle.Job memory j0, uint8 kind, bool confirmed)
        internal
        view
        returns (address[6] memory who, uint256[6] memory amt)
    {
        uint256 P0 = j0.escrow;
        uint256 F0 = j0.feeBudget;
        uint256 B0 = j0.proverBond;
        uint256 C0 = j0.challengerBond;
        uint256 D0 = j0.claimBond;
        uint256 bt = BOUNTY < B0 ? BOUNTY : B0;
        who = [j0.client, j0.prover, j0.challenger, j0.claimant, treasuryAddr, arbiterAddr];
        if (kind == K_REFUND) {
            amt[0] = P0 + F0;
        } else if (kind == K_NOCOMMIT) {
            amt[0] = P0 + F0;
            amt[4] = B0;
        } else if (kind == K_UNAUDITED) {
            amt[0] = F0;
            amt[1] = P0 + B0;
        } else if (kind == K_AUDITED) {
            amt[0] = F0;
            amt[1] = P0 + B0;
            amt[2] = C0;
        } else if (kind == K_NOEVIDENCE) {
            amt[0] = P0 + F0;
            amt[2] = C0 + bt;
            amt[4] = B0 - bt;
        } else if (kind == K_UNAPPEALED) {
            amt[0] = P0 + F0;
            amt[2] = C0;
            amt[3] = D0 + bt;
            amt[4] = B0 - bt;
        } else if (kind == K_ARB_PASS) {
            amt[0] = F0; // the refuted claim repays the fee
            amt[1] = P0 + B0 + (j0.claimVerdict == DiffSettle.Verdict.Fail ? D0 - F0 : 0);
            amt[2] = C0;
            amt[3] = j0.claimVerdict == DiffSettle.Verdict.Grey ? D0 - F0 : 0;
            amt[5] = F0;
        } else if (kind == K_ARB_FAIL) {
            uint256 b2 = confirmed ? bt : 0;
            amt[0] = P0 + F0; // escrow back, fee repaid from the bond
            amt[2] = C0;
            amt[3] = D0 + b2;
            amt[4] = B0 - b2 - F0;
            amt[5] = F0;
        } else {
            amt[0] = P0 + F0;
            amt[1] = B0;
            amt[2] = C0;
            amt[3] = D0;
        }
    }

    /// Bookkeeping around any call that may close job `id`.
    function _afterSettle(
        uint256 id,
        DiffSettle.Job memory j0,
        uint256 coalitionBefore,
        uint256[] memory snap,
        uint8 kind,
        bool confirmed
    ) internal {
        DiffSettle.Job memory j = ds.getJob(id);
        if (j.prover == prover) coalitionNet[id] += int256(_coalition()) - int256(coalitionBefore);
        if (j0.stage == DiffSettle.Stage.Closed) {
            if (j.outcome != j0.outcome) outcomeChanged = true;
            return;
        }
        if (j.stage != DiffSettle.Stage.Closed) return;
        settleCount[id]++;
        outcomeOf[id] = j.outcome;
        outcomeCount[uint256(j.outcome)]++;
        if (j.prover == prover && j.outcome == DiffSettle.Outcome.Slashed && (j.challenger == alias_ || j.claimant == alias_)) {
            aliasSlashes++;
        }
        // no normal close without delivered evidence (and the handler really put those blobs in a tx)
        if (j.outcome == DiffSettle.Outcome.AuditPassed || j.outcome == DiffSettle.Outcome.AppealPassed) {
            if (j.deliveredMask != j.requiredMask || j.requiredMask == 0) closedWithoutEvidence = true;
            for (uint256 l = 1; l <= uint256(T) + 2; ++l) {
                if ((j.requiredMask >> l) & 1 == 1 && supplied[id][l] != (uint256(1) << vhOf[l].length) - 1) {
                    closedWithoutEvidence = true;
                }
            }
        }
        if (j.outcome == DiffSettle.Outcome.UnauditedSettled && j.challenger != address(0)) {
            closedWithoutEvidence = true;
        }
        if (j.prover == prover && j.outcome == DiffSettle.Outcome.Slashed && coalitionNet[id] >= 0) {
            coalitionProfited = true;
        }
        // exact per-role split
        (address[6] memory who, uint256[6] memory amt) = _expected(j0, kind, confirmed);
        for (uint256 i; i < actors.length; ++i) {
            uint256 want;
            for (uint256 r; r < 6; ++r) {
                if (who[r] == actors[i]) want += amt[r];
            }
            if (ds.credit(actors[i]) - snap[i] != want) splitMismatch = true;
        }
    }

    // ------------------------------------------------------------------ actions
    function post(uint256 extra) external {
        if (ids.length >= 40) return;
        uint256 value = P + FEE + (extra % 3) * 1 ether;
        vm.deal(client, client.balance + value);
        vm.prank(client);
        uint256 id = ds.postJob{value: value}(spec());
        ids.push(id);
        deposited += value;
        calls["post"]++;
    }

    function cancel(uint256 seed) external {
        (bool ok, uint256 id) = _pick(seed);
        if (!ok || ds.getJob(id).stage != DiffSettle.Stage.Posted) return;
        DiffSettle.Job memory j0 = ds.getJob(id);
        uint256 cb = _coalition();
        uint256[] memory snap = _creditsSnapshot();
        vm.prank(client);
        ds.cancel(id);
        _afterSettle(id, j0, cb, snap, K_REFUND, false);
        calls["cancel"]++;
    }

    function accept(uint256 seed, uint256 who, uint256 extra) external {
        (bool ok, uint256 id) = _pick(seed);
        if (!ok) return;
        DiffSettle.Job memory j = ds.getJob(id);
        if (j.stage != DiffSettle.Stage.Posted || block.number > j.deadline) return;
        address p = provers[who % provers.length];
        uint256 bond = B + (extra % 2) * 0.5 ether;
        vm.deal(p, p.balance + bond);
        vm.prank(p);
        ds.accept{value: bond}(id);
        deposited += bond;
        if (p == prover) coalitionNet[id] -= int256(bond);
        calls["accept"]++;
    }

    function commit(uint256 seed) external {
        (bool ok, uint256 id) = _pick(seed);
        if (!ok) return;
        DiffSettle.Job memory j = ds.getJob(id);
        if (j.stage != DiffSettle.Stage.Accepted || block.number > j.deadline) return;
        vm.prank(j.prover);
        ds.commit(id, root, IMAGE, _proof(0));
        calls["commit"]++;
    }

    function challenge(uint256 seed, uint256 who) external {
        (bool ok, uint256 id) = _pick(seed);
        if (!ok) return;
        DiffSettle.Job memory j = ds.getJob(id);
        if (j.stage != DiffSettle.Stage.Committed || block.number > j.deadline) return;
        address c = reporters[who % reporters.length];
        vm.deal(c, c.balance + C);
        vm.prank(c);
        ds.challenge{value: C}(id);
        deposited += C;
        if (c == alias_ && j.prover == prover) coalitionNet[id] -= int256(C);
        calls["challenge"]++;
    }

    function reveal(uint256 seed, bytes32 randSeed) external {
        (bool ok, uint256 id) = _pick(seed);
        if (!ok) return;
        DiffSettle.Job memory j = ds.getJob(id);
        if (j.stage != DiffSettle.Stage.Challenged) return;
        if (block.number <= uint256(j.challengeBlock) + 2) vm.roll(uint256(j.challengeBlock) + 3);
        if (block.number > j.deadline) return;
        vm.setBlockhash(uint256(j.challengeBlock) + 2, keccak256(abi.encode(randSeed)));
        ds.reveal(id);
        calls["reveal"]++;
    }

    /// Deliver up to `count` of the objects still missing (honest blobs, possibly a partial response).
    function deliver(uint256 seed, uint256 count) external {
        (bool ok, uint256 id) = _pick(seed);
        if (!ok) return;
        DiffSettle.Job memory j = ds.getJob(id);
        if (j.stage != DiffSettle.Stage.Revealed || block.number > j.deadline) return;
        uint256 missing = j.requiredMask & ~j.deliveredMask;
        uint256 n;
        for (uint256 l; l < 256; ++l) {
            if ((missing >> l) & 1 == 1) n++;
        }
        uint256 take = count == type(uint256).max ? n : 1 + count % n;
        uint256[] memory leaves = new uint256[](take);
        uint256 k;
        for (uint256 l; l < 256 && k < take; ++l) {
            if ((missing >> l) & 1 == 1) leaves[k++] = l;
        }
        _deliver(id, leaves);
        calls["deliver"]++;
    }

    /// A malformed delivery that must revert: wrong or missing blob, blob index past the end,
    /// forged content / length / descriptor / position, altered hash list.
    function deliverBad(uint256 seed, uint256 kind) external {
        (bool ok, uint256 id) = _pick(seed);
        if (!ok) return;
        DiffSettle.Job memory j = ds.getJob(id);
        if (j.stage != DiffSettle.Stage.Revealed || block.number > j.deadline) return;
        uint256 missing = j.requiredMask & ~j.deliveredMask;
        uint256 leaf;
        while (leaf < 256 && (missing >> leaf) & 1 == 0) leaf++;
        uint256 nb = vhOf[leaf].length;
        uint256 take = nb < 6 ? nb : 6;
        DiffSettle.Item memory it = _item(leaf, 0, take, 0);
        bytes32[] memory h = new bytes32[](take);
        for (uint256 b; b < take; ++b) {
            h[b] = vhOf[leaf][b];
        }
        kind %= 7;
        if (kind == 0) h[0] = keccak256(abi.encode("wrong blob", seed));
        else if (kind == 1) h = new bytes32[](0);
        else if (kind == 2) it.txBlobIndex = uint32(1 + seed % 5);
        else if (kind == 3) it.contentDigest = keccak256("forged content");
        else if (kind == 4) it.descriptorHash = keccak256("latent|float32|1,4,32,32|simple31-v1");
        else if (kind == 5) it.byteLength += 1;
        else it.vhashes[0] = keccak256("altered list");
        DiffSettle.Item[] memory items = new DiffSettle.Item[](1);
        items[0] = it;
        vm.blobhashes(h);
        try ds.deliver(id, items) {
            badDeliveryAccepted = true;
        } catch {}
        calls["deliverBad"]++;
    }

    function report(uint256 seed, uint256 who, uint256 checkSeed, uint64 residual) external {
        (bool ok, uint256 id) = _pick(seed);
        if (!ok) return;
        DiffSettle.Job memory j = ds.getJob(id);
        if (j.stage != DiffSettle.Stage.Responded || block.number > j.deadline) return;
        uint256[] memory c = new uint256[](T + 2);
        uint256 n;
        c[n++] = 0;
        for (uint256 s = 1; s <= T; ++s) {
            if ((j.stepMask >> s) & 1 == 1) c[n++] = s;
        }
        c[n++] = T + 1;
        uint16 check = uint16(c[checkSeed % n]);
        uint64 r = residual % 3 == 0 ? residual % (TAU_PASS + 1) : residual % (2 * TAU_FAIL);
        if (check == T + 1) r = uint64((uint256(r) * 1e6) % (2 * uint256(TAU_IMG_FAIL)));
        (uint64[] memory tp,) = ds.profile(profileId);
        bool claim = r > tp[check];
        address rep = reporters[who % reporters.length];
        vm.deal(rep, rep.balance + D);
        vm.prank(rep);
        ds.report{value: claim ? D : 0}(id, check, r);
        if (claim) {
            deposited += D;
            if (rep == alias_ && j.prover == prover) coalitionNet[id] -= int256(D);
        }
        calls[claim ? bytes32("claim") : bytes32("passReport")]++;
    }

    function appeal(uint256 seed) external {
        (bool ok, uint256 id) = _pick(seed);
        if (!ok) return;
        DiffSettle.Job memory j = ds.getJob(id);
        if (j.stage != DiffSettle.Stage.FailClaimed || block.number > j.deadline) return;
        vm.prank(j.prover);
        ds.appeal(id);
        calls["appeal"]++;
    }

    function arbitrate(uint256 seed, uint256 verdictSeed) external {
        (bool ok, uint256 id) = _pick(seed);
        if (!ok) return;
        DiffSettle.Job memory j0 = ds.getJob(id);
        if (j0.stage != DiffSettle.Stage.Escalated || block.number > j0.deadline) return;
        uint32[] memory steps = new uint32[](K);
        uint256 n;
        for (uint256 s = 1; s <= T && n < K; ++s) {
            if ((j0.stepMask >> s) & 1 == 1) steps[n++] = uint32(s);
        }
        bool pass = verdictSeed % 2 == 0;
        // the fail verdict lands on the smallest challenged step or on the image check
        uint256 failCheck = pass ? 99 : (verdictSeed % 3 == 0 ? uint256(T) + 1 : steps[0]);
        uint64 failValue = failCheck == T + 1 ? TAU_IMG_PASS + 1 : TAU_PASS + 1 + uint64(verdictSeed % 1000);
        uint64[] memory r = _residuals(steps, TAU_PASS, failCheck, failValue);
        bool confirmed = !pass && j0.claimCheck == failCheck;
        uint256 cb = _coalition();
        uint256[] memory snap = _creditsSnapshot();
        vm.prank(arbiterAddr);
        ds.arbitrate(id, r);
        _afterSettle(id, j0, cb, snap, pass ? K_ARB_PASS : K_ARB_FAIL, confirmed);
        calls["arbitrate"]++;
    }

    function finalize(uint256 seed) external {
        (bool ok, uint256 id) = _pick(seed);
        if (!ok) return;
        DiffSettle.Job memory j0 = ds.getJob(id);
        uint256 cb = _coalition();
        uint256[] memory snap = _creditsSnapshot();
        try ds.finalize(id) {
            if (j0.stage == DiffSettle.Stage.Closed) doubleSettle = true;
            _afterSettle(id, j0, cb, snap, _kindOf(j0.stage, true), false);
            calls["finalize"]++;
        } catch {}
    }

    function timeout(uint256 seed) external {
        (bool ok, uint256 id) = _pick(seed);
        if (!ok) return;
        DiffSettle.Job memory j0 = ds.getJob(id);
        uint256 cb = _coalition();
        uint256[] memory snap = _creditsSnapshot();
        try ds.timeout(id) {
            if (j0.stage == DiffSettle.Stage.Closed) doubleSettle = true;
            _afterSettle(id, j0, cb, snap, _kindOf(j0.stage, false), false);
            calls["timeout"]++;
        } catch {}
    }

    /// Try every settling entry point on a job that is already closed: any success is a double settlement.
    function resettle(uint256 seed) external {
        (bool ok, uint256 id) = _pick(seed);
        if (!ok || ds.getJob(id).stage != DiffSettle.Stage.Closed) return;
        vm.roll(block.number + 50);
        try ds.finalize(id) {
            doubleSettle = true;
        } catch {}
        try ds.timeout(id) {
            doubleSettle = true;
        } catch {}
        vm.prank(client);
        try ds.cancel(id) {
            doubleSettle = true;
        } catch {}
        vm.prank(arbiterAddr);
        try ds.arbitrate(id, new uint64[](K + 2)) {
            doubleSettle = true;
        } catch {}
        calls["resettle"]++;
    }

    /// Liveness: past its deadline every non-terminal job has an exit that anyone can take.
    function exitAfterDeadline(uint256 seed) external {
        (bool ok, uint256 id) = _pick(seed);
        if (!ok) return;
        DiffSettle.Job memory j0 = ds.getJob(id);
        if (j0.stage == DiffSettle.Stage.Closed) return;
        vm.roll(uint256(j0.deadline) + 1);
        uint256 cb = _coalition();
        uint256[] memory snap = _creditsSnapshot();
        bool success = j0.stage == DiffSettle.Stage.Committed || j0.stage == DiffSettle.Stage.Responded;
        vm.prank(address(0xBEEF)); // an unrelated keeper
        if (success) {
            try ds.finalize(id) {} catch {
                exitFailed = true;
            }
        } else {
            try ds.timeout(id) {} catch {
                exitFailed = true;
            }
        }
        if (ds.getJob(id).stage != DiffSettle.Stage.Closed) exitFailed = true;
        _afterSettle(id, j0, cb, snap, _kindOf(j0.stage, success), false);
        calls["exit"]++;
    }

    function withdraw(uint256 who) external {
        address a = actors[who % actors.length];
        uint256 amount = ds.credit(a);
        if (amount == 0) return;
        vm.prank(a);
        try ds.withdraw() {
            withdrawn += amount;
            calls["withdraw"]++;
        } catch {
            // only the rejecting prover may fail, and it keeps its credit
            if (a != address(rej) || ds.credit(a) != amount) roleViolation = true;
            calls["withdrawRefused"]++;
        }
    }

    function forceSend(uint256 amount) external {
        amount = 1 + amount % 1 ether;
        vm.deal(address(this), address(this).balance + amount);
        new ForceSender{value: amount}(payable(address(ds)));
        forced += amount;
        calls["forceSend"]++;
    }

    function advance(uint256 blocks) external {
        vm.roll(block.number + 1 + blocks % 4);
    }

    /// Move one open job a single step along a randomly chosen branch of the state machine.
    function progress(uint256 seed, uint256 choice) external {
        if (ids.length == 0) return;
        uint256 idx = seed % ids.length;
        uint256 id;
        bool found;
        for (uint256 i; i < ids.length && i < 6; ++i) {
            id = ids[(idx + i) % ids.length];
            if (ds.getJob(id).stage != DiffSettle.Stage.Closed) {
                found = true;
                idx = (idx + i) % ids.length;
                break;
            }
        }
        if (!found) {
            this.post(choice);
            return;
        }
        DiffSettle.Stage st = ds.getJob(id).stage;
        uint256 c = choice % 16;
        uint256 r = choice >> 8;
        if (c == 15) {
            this.exitAfterDeadline(idx);
            return;
        }
        c %= 8;
        if (st == DiffSettle.Stage.Posted) {
            if (c == 0) this.cancel(idx);
            else this.accept(idx, r, r >> 4);
        } else if (st == DiffSettle.Stage.Accepted) {
            this.commit(idx);
        } else if (st == DiffSettle.Stage.Committed) {
            if (c == 0) this.exitAfterDeadline(idx); // unaudited settlement
            else this.challenge(idx, r);
        } else if (st == DiffSettle.Stage.Challenged) {
            if (c == 7) this.exitAfterDeadline(idx); // nobody reveals
            else this.reveal(idx, bytes32(choice));
        } else if (st == DiffSettle.Stage.Revealed) {
            if (c == 7) this.exitAfterDeadline(idx); // abandon: response timeout
            else if (c == 6) this.deliverBad(idx, r);
            else this.deliver(idx, c < 4 ? type(uint256).max : r);
        } else if (st == DiffSettle.Stage.Responded) {
            if (c == 0) this.exitAfterDeadline(idx);
            else this.report(idx, r, r >> 3, uint64(r >> 11));
        } else if (st == DiffSettle.Stage.FailClaimed) {
            if (c < 5) this.appeal(idx);
            else this.exitAfterDeadline(idx);
        } else if (st == DiffSettle.Stage.Escalated) {
            if (c < 6) this.arbitrate(idx, r);
            else this.exitAfterDeadline(idx);
        }
    }

    // extra entry points: raise the weight of `progress` so deep paths are reached within one run
    function progressAgain(uint256 seed, uint256 choice) external {
        this.progress(seed, choice);
    }

    function progressMore(uint256 seed, uint256 choice) external {
        this.progress(seed, choice);
    }

    function progressMost(uint256 seed, uint256 choice) external {
        this.progress(seed, choice);
    }

    function checkOutcomesStable() external {
        for (uint256 i; i < ids.length; ++i) {
            uint256 id = ids[i];
            if (settleCount[id] != 0 && ds.getJob(id).outcome != outcomeOf[id]) outcomeChanged = true;
        }
    }
}

contract DiffSettleInvariantTest {
    Cheats internal constant vm = Cheats(address(uint160(uint256(keccak256("hevm cheat code")))));
    string internal constant COUNTS = "../results/chain/invariant_action_counts.csv";

    struct FuzzSelector {
        address addr;
        bytes4[] selectors;
    }

    DSHandler internal handler;
    DiffSettle internal ds;

    function setUp() public {
        handler = new DSHandler();
        ds = handler.dsAddr();
    }

    function targetContracts() public view returns (address[] memory t) {
        t = new address[](1);
        t[0] = address(handler);
    }

    function targetSelectors() public view returns (FuzzSelector[] memory s) {
        bytes4[] memory sel = new bytes4[](22);
        sel[0] = DSHandler.post.selector;
        sel[1] = DSHandler.cancel.selector;
        sel[2] = DSHandler.accept.selector;
        sel[3] = DSHandler.commit.selector;
        sel[4] = DSHandler.challenge.selector;
        sel[5] = DSHandler.reveal.selector;
        sel[6] = DSHandler.deliver.selector;
        sel[7] = DSHandler.deliverBad.selector;
        sel[8] = DSHandler.report.selector;
        sel[9] = DSHandler.appeal.selector;
        sel[10] = DSHandler.arbitrate.selector;
        sel[11] = DSHandler.finalize.selector;
        sel[12] = DSHandler.timeout.selector;
        sel[13] = DSHandler.resettle.selector;
        sel[14] = DSHandler.exitAfterDeadline.selector;
        sel[15] = DSHandler.withdraw.selector;
        sel[16] = DSHandler.forceSend.selector;
        sel[17] = DSHandler.advance.selector;
        sel[18] = DSHandler.progress.selector;
        sel[19] = DSHandler.progressAgain.selector;
        sel[20] = DSHandler.progressMore.selector;
        sel[21] = DSHandler.progressMost.selector;
        s = new FuzzSelector[](1);
        s[0] = FuzzSelector(address(handler), sel);
    }

    /// Funds: balance >= liabilities (ETH can be force-sent); liabilities == open buckets + credits;
    /// balance == deposits - withdrawals + force-sent ETH.
    function invariant_conservation() public view {
        uint256 buckets;
        for (uint256 i; i < handler.jobCount(); ++i) {
            DiffSettle.Job memory j = ds.getJob(i);
            buckets += uint256(j.escrow) + j.feeBudget + j.proverBond + j.challengerBond + j.claimBond;
        }
        uint256 credits;
        for (uint256 i; i < handler.actorCount(); ++i) {
            credits += ds.credit(handler.actors(i));
        }
        require(address(ds).balance >= ds.totalLiabilities(), "balance >= liabilities");
        require(ds.totalLiabilities() == buckets + credits, "liabilities == buckets + credits");
        require(address(ds).balance == handler.deposited() - handler.withdrawn() + handler.forced(), "ledger");
        require(address(ds).balance - ds.totalLiabilities() == handler.forced(), "only forced ETH is unowed");
    }

    /// Each job is settled at most once (no settling call succeeds on a closed job), its outcome never
    /// changes, and a closed job holds no funds.
    function invariant_settledAtMostOnce() public {
        handler.checkOutcomesStable();
        require(!handler.doubleSettle(), "a closed job was settled again");
        require(!handler.outcomeChanged(), "outcome changed after settlement");
        for (uint256 i; i < handler.jobCount(); ++i) {
            require(handler.settleCount(i) <= 1, "settled twice");
            DiffSettle.Job memory j = ds.getJob(i);
            if (j.stage == DiffSettle.Stage.Closed) {
                require(handler.settleCount(i) == 1, "closed exactly once");
                require(j.escrow == 0 && j.feeBudget == 0 && j.proverBond == 0, "closed job empty");
                require(j.challengerBond == 0 && j.claimBond == 0, "closed job empty");
            }
        }
    }

    /// No normal close without the complete evidence (and only blobs the handler supplied count);
    /// malformed deliveries never count; unaudited closes only for unchallenged jobs.
    function invariant_noCloseWithoutEvidence() public view {
        require(!handler.closedWithoutEvidence(), "closed without evidence");
        require(!handler.badDeliveryAccepted(), "malformed delivery accepted");
        for (uint256 i; i < handler.jobCount(); ++i) {
            uint256 dm = ds.getJob(i).deliveredMask;
            for (uint256 l = 1; l <= 8; ++l) {
                if ((dm >> l) & 1 == 1) {
                    require(handler.supplied(i, l) == (l == 8 ? 0xff : 1), "delivered without its blobs");
                }
            }
        }
    }

    /// Buckets match the stage, and every settlement pays exactly the split of section 6 per role.
    function invariant_roleSeparatedAccounting() public view {
        require(!handler.roleViolation(), "role accounting");
        require(!handler.splitMismatch(), "settlement split differs from the specification");
        for (uint256 i; i < handler.jobCount(); ++i) {
            DiffSettle.Job memory j = ds.getJob(i);
            DiffSettle.Stage st = j.stage;
            if (st == DiffSettle.Stage.Closed) continue;
            require(j.escrow >= 5 ether && j.feeBudget == 0.05 ether, "client buckets");
            if (st == DiffSettle.Stage.Posted) require(j.proverBond == 0, "no bond before accept");
            else require(j.proverBond >= 1 ether, "prover bond held");
            bool challenged = st >= DiffSettle.Stage.Challenged;
            require(challenged == (j.challengerBond == 0.1 ether), "challenger bond iff challenged");
            bool claimed = st == DiffSettle.Stage.FailClaimed || st == DiffSettle.Stage.Escalated;
            require(claimed == (j.claimBond == 0.2 ether), "claim bond iff claim pending");
        }
    }

    /// Every non-terminal stage has an exit after its deadline (also with a prover that rejects ETH).
    function invariant_exitsAfterDeadline() public view {
        require(!handler.exitFailed(), "stuck job");
    }

    /// A14: challenging / disputing oneself through a related address and abandoning never pays.
    function invariant_selfChallengeUnprofitable() public view {
        require(!handler.coalitionProfited(), "coalition profited from a slash");
    }

    /// T5: the handler's own counts of successful actions and reached outcomes, one line per run.
    function afterInvariant() public {
        string[20] memory names = ["post", "cancel", "accept", "commit", "challenge", "reveal", "deliver",
            "deliverBad", "claim", "passReport", "appeal", "arbitrate", "finalize", "timeout", "resettle", "exit",
            "withdraw", "withdrawRefused", "forceSend", "aliasSlashes"];
        string memory line;
        for (uint256 i; i < names.length; ++i) {
            uint256 v = i == 19 ? handler.aliasSlashes() : handler.calls(bytes32(bytes(names[i])));
            line = string.concat(line, names[i], "=", vm.toString(v), ",");
        }
        for (uint256 o = 1; o <= 6; ++o) {
            line = string.concat(line, "outcome", vm.toString(o), "=", vm.toString(handler.outcomeCount(o)), o < 6 ? "," : "");
        }
        vm.writeLine(COUNTS, line);
    }
}

/// Non-vacuity check: a fixed pseudo-random schedule of handler actions must reach every action and
/// every outcome, while the properties hold.
contract DiffSettleHandlerCoverageTest {
    event log_named_uint(string key, uint256 val);

    string[19] internal names = ["post", "cancel", "accept", "commit", "challenge", "reveal", "deliver", "deliverBad",
        "claim", "passReport", "appeal", "arbitrate", "finalize", "timeout", "resettle", "exit", "withdraw",
        "withdrawRefused", "forceSend"];
    uint256[19] internal total;
    uint256[7] internal outcomes;
    uint256 internal aliasTotal;

    function _run(uint256 salt, uint256 steps) internal {
        DSHandler h = new DSHandler();
        for (uint256 i; i < steps; ++i) {
            uint256 r = uint256(keccak256(abi.encode(salt, i)));
            uint256 a = r % 28;
            uint256 x = r >> 8;
            uint256 y = r >> 72;
            if (a == 0) h.post(x);
            else if (a == 1) h.cancel(x);
            else if (a == 2) h.accept(x, y, x >> 3);
            else if (a == 3) h.commit(x);
            else if (a == 4) h.challenge(x, y);
            else if (a == 5) h.reveal(x, bytes32(r));
            else if (a == 6) h.deliver(x, y);
            else if (a == 7) h.deliverBad(x, y);
            else if (a == 8) h.report(x, y, x >> 5, uint64(y >> 9));
            else if (a == 9) h.appeal(x);
            else if (a == 10) h.arbitrate(x, y);
            else if (a == 11) h.finalize(x);
            else if (a == 12) h.timeout(x);
            else if (a == 13) h.resettle(x);
            else if (a == 14) h.exitAfterDeadline(x);
            else if (a == 15) h.withdraw(x);
            else if (a == 16) h.forceSend(x);
            else if (a == 17) h.advance(x);
            else h.progress(x, y);
        }
        for (uint256 i; i < names.length; ++i) {
            total[i] += h.calls(bytes32(bytes(names[i])));
        }
        for (uint256 o = 1; o <= 6; ++o) {
            outcomes[o] += h.outcomeCount(o);
        }
        aliasTotal += h.aliasSlashes();
        require(!h.exitFailed() && !h.closedWithoutEvidence() && !h.coalitionProfited(), "properties");
        require(!h.roleViolation() && !h.outcomeChanged() && !h.splitMismatch(), "properties");
        require(!h.doubleSettle() && !h.badDeliveryAccepted(), "properties");
    }

    function testHandlerReachesEveryPath() public {
        for (uint256 salt; salt < 5; ++salt) {
            _run(salt, 1000);
        }
        for (uint256 i; i < names.length; ++i) {
            emit log_named_uint(names[i], total[i]);
            require(total[i] > 0, "every action reached");
        }
        string[7] memory on = ["", "UnauditedSettled", "AuditPassed", "AppealPassed", "Slashed", "Voided", "Cancelled"];
        for (uint256 o = 1; o <= 6; ++o) {
            emit log_named_uint(on[o], outcomes[o]);
            require(outcomes[o] > 0, "every outcome reached");
        }
        emit log_named_uint("aliasSlashes", aliasTotal);
        require(aliasTotal > 0, "A14 scenario reached");
    }
}

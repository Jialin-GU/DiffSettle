// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import {SpotCheck} from "../src/SpotCheck.sol";
import {Golden} from "./Golden.sol";

/// Minimal cheatcode interface (avoids pulling forge-std).
interface Vm {
    function roll(uint256) external;
    function setBlockhash(uint256, bytes32) external;
    function deal(address, uint256) external;
    function prank(address) external;
    function expectRevert(bytes4) external;
    function expectRevert(bytes calldata) external;
    function expectRevert() external;
}

contract Actor {
    receive() external payable {}
}

/// Re-enters finalize() when paid, to check that bonds cannot be withdrawn twice.
contract Reenterer {
    SpotCheck public sc;
    uint256 public id;
    uint256 public hits;

    function arm(SpotCheck sc_, uint256 id_) external {
        sc = sc_;
        id = id_;
    }

    function challenge(SpotCheck sc_, uint256 id_) external payable {
        sc_.challenge{value: msg.value}(id_);
    }

    receive() external payable {
        hits++;
        if (hits == 1) {
            try sc.finalize(id) {} catch {}
        }
    }
}

contract SpotCheckTest {
    Vm constant vm = Vm(address(uint160(uint256(keccak256("hevm cheat code")))));
    SpotCheck sc;
    Actor prover;
    Actor challenger;
    Actor arbiter;
    uint256 constant BOND = 1 ether;
    uint256 constant CBOND = 0.1 ether;

    function setUp() public {
        prover = new Actor();
        challenger = new Actor();
        arbiter = new Actor();
        sc = new SpotCheck(BOND, CBOND, address(arbiter));
        vm.deal(address(prover), 10 ether);
        vm.deal(address(challenger), 10 ether);
    }

    // ---------------------------------------------------------------- test-only Merkle builder
    function _levels(bytes32[] memory d) internal pure returns (bytes32[][] memory lv) {
        uint256 size = 1;
        uint256 depth;
        while (size < d.length) {
            size <<= 1;
            depth++;
        }
        lv = new bytes32[][](depth + 1);
        lv[0] = new bytes32[](size);
        for (uint256 i; i < d.length; ++i) {
            lv[0][i] = sha256(abi.encodePacked(bytes1(0x00), d[i]));
        }
        for (uint256 l = 1; l <= depth; ++l) {
            lv[l] = new bytes32[](lv[l - 1].length / 2);
            for (uint256 i; i < lv[l].length; ++i) {
                lv[l][i] = sha256(abi.encodePacked(bytes1(0x01), lv[l - 1][2 * i], lv[l - 1][2 * i + 1]));
            }
        }
    }

    function _proof(bytes32[][] memory lv, uint256 idx) internal pure returns (bytes32[] memory p) {
        p = new bytes32[](lv.length - 1);
        for (uint256 l; l + 1 < lv.length; ++l) {
            p[l] = lv[l][idx ^ 1];
            idx >>= 1;
        }
    }

    function _opening(bytes32[] memory d, bytes32[][] memory lv, uint32[] memory steps, uint32 T)
        internal
        pure
        returns (bytes32[] memory dig, bytes32[][] memory prf)
    {
        uint256 m = 2 * steps.length + 3;
        dig = new bytes32[](m);
        prf = new bytes32[][](m);
        for (uint256 i; i < m; ++i) {
            uint256 leaf;
            if (i < 2 * steps.length) leaf = uint256(steps[i / 2]) + (i % 2);
            else if (i == m - 3) leaf = 1;
            else if (i == m - 2) leaf = uint256(T) + 1;
            else leaf = uint256(T) + 2;
            dig[i] = d[leaf];
            prf[i] = _proof(lv, leaf);
        }
    }

    function _eq(uint32[] memory a, uint32[] memory b) internal pure returns (bool) {
        if (a.length != b.length) return false;
        for (uint256 i; i < a.length; ++i) {
            if (a[i] != b[i]) return false;
        }
        return true;
    }

    // ---------------------------------------------------------------- golden vectors (Python <-> Solidity)
    function testGoldenRootAndProofs() public view {
        bytes32[] memory d = Golden.digests();
        bytes32[][] memory lv = _levels(d);
        require(lv[lv.length - 1][0] == Golden.ROOT, "root differs from vgen.spec");
        for (uint256 i; i < d.length; ++i) {
            require(sc.verifyProof(Golden.ROOT, d[i], i, d.length, _proof(lv, i)), "proof");
            require(!sc.verifyProof(Golden.ROOT, d[i], (i + 1) % d.length, d.length, _proof(lv, i)), "index");
        }
        require(sc.verifyProof(Golden.ROOT, d[7], 7, d.length, Golden.proof7()), "python proof");
        require(!sc.verifyProof(Golden.ROOT, d[7], d.length, d.length, Golden.proof7()), "out of range");
    }

    function testGoldenChallengeSteps() public view {
        require(_eq(sc.challengeSteps(Golden.RAND, Golden.ROOT, Golden.T, Golden.K), Golden.steps()), "steps");
        require(_eq(sc.challengeSteps(Golden.RAND, Golden.ROOT, 5, 9), Golden.stepsAll()), "k > T");
    }

    function testDepth() public view {
        require(sc.depth(1) == 0 && sc.depth(2) == 1 && sc.depth(3) == 2 && sc.depth(4) == 2, "small");
        require(sc.depth(23) == 5 && sc.depth(33) == 6 && sc.depth(53) == 6 && sc.depth(64) == 6, "large");
    }

    // ---------------------------------------------------------------- protocol flows
    function _commit() internal returns (uint256 id, bytes32[] memory d, bytes32[][] memory lv) {
        d = Golden.digests();
        lv = _levels(d);
        vm.prank(address(prover));
        id = sc.commit{value: BOND}(Golden.ROOT, d[0], Golden.T, Golden.K, _proof(lv, 0));
    }

    function _challenge(uint256 id) internal returns (uint32[] memory steps) {
        uint64 cb = sc.getJob(id).commitBlock;
        vm.roll(uint256(cb) + 3);
        vm.setBlockhash(uint256(cb) + 2, Golden.RAND);
        vm.prank(address(challenger));
        steps = sc.challenge{value: CBOND}(id);
        require(_eq(steps, Golden.steps()), "challenge uses blockhash(commit + delay)");
    }

    function testHonestFlowReturnsBonds() public {
        (uint256 id, bytes32[] memory d, bytes32[][] memory lv) = _commit();
        uint32[] memory steps = _challenge(id);
        (bytes32[] memory dig, bytes32[][] memory prf) = _opening(d, lv, steps, Golden.T);
        vm.prank(address(prover));
        sc.respond(id, dig, prf);
        vm.roll(block.number + sc.DISPUTE_WINDOW() + 1);
        uint256 p0 = address(prover).balance;
        uint256 c0 = address(challenger).balance;
        sc.finalize(id);
        require(address(prover).balance == p0 + BOND, "prover bond back");
        require(address(challenger).balance == c0 + CBOND, "challenger bond back");
        vm.expectRevert(SpotCheck.BadState.selector);
        sc.finalize(id);
    }

    function testUnchallengedFinalize() public {
        (uint256 id,,) = _commit();
        vm.expectRevert(SpotCheck.BadState.selector);
        sc.finalize(id);
        vm.roll(block.number + sc.CHALLENGE_WINDOW() + 1);
        uint256 p0 = address(prover).balance;
        sc.finalize(id);
        require(address(prover).balance == p0 + BOND, "bond back");
    }

    function testTimeoutSlashesProver() public {
        (uint256 id,,) = _commit();
        _challenge(id);
        vm.expectRevert(SpotCheck.BadState.selector);
        sc.timeout(id);
        vm.roll(block.number + sc.RESPONSE_WINDOW() + 1);
        uint256 c0 = address(challenger).balance;
        sc.timeout(id);
        require(address(challenger).balance == c0 + BOND + CBOND, "challenger takes bonds");
    }

    function testDisputeResolvedAgainstProver() public {
        (uint256 id, bytes32[] memory d, bytes32[][] memory lv) = _commit();
        uint32[] memory steps = _challenge(id);
        (bytes32[] memory dig, bytes32[][] memory prf) = _opening(d, lv, steps, Golden.T);
        sc.respond(id, dig, prf);
        vm.prank(address(challenger));
        sc.dispute{value: CBOND}(id, steps[0]);
        vm.expectRevert(SpotCheck.NotArbiter.selector);
        sc.resolve(id, true);
        uint256 c0 = address(challenger).balance;
        vm.prank(address(arbiter));
        sc.resolve(id, true);
        require(address(challenger).balance == c0 + BOND + 2 * CBOND, "disputer takes all");
    }

    function testDisputeResolvedForProver() public {
        (uint256 id, bytes32[] memory d, bytes32[][] memory lv) = _commit();
        uint32[] memory steps = _challenge(id);
        (bytes32[] memory dig, bytes32[][] memory prf) = _opening(d, lv, steps, Golden.T);
        sc.respond(id, dig, prf);
        vm.prank(address(challenger));
        sc.dispute{value: CBOND}(id, steps[1]);
        uint256 p0 = address(prover).balance;
        vm.prank(address(arbiter));
        sc.resolve(id, false);
        require(address(prover).balance == p0 + BOND + 2 * CBOND, "prover takes all");
    }

    function testRespondRejectsWrongOpening() public {
        (uint256 id, bytes32[] memory d, bytes32[][] memory lv) = _commit();
        uint32[] memory steps = _challenge(id);
        (bytes32[] memory dig, bytes32[][] memory prf) = _opening(d, lv, steps, Golden.T);
        dig[1] = keccak256("forged state");
        vm.expectRevert(abi.encodeWithSelector(SpotCheck.BadProof.selector, uint256(steps[0]) + 1));
        sc.respond(id, dig, prf);
        // openings for steps other than the challenged ones are rejected too
        uint32[] memory other = new uint32[](steps.length);
        for (uint256 i; i < steps.length; ++i) {
            other[i] = steps[i] == 1 ? 2 : steps[i] - 1;
        }
        (dig, prf) = _opening(d, lv, other, Golden.T);
        vm.expectRevert();
        sc.respond(id, dig, prf);
    }

    function testCommitRejectsBadJobProofAndBond() public {
        bytes32[] memory d = Golden.digests();
        bytes32[][] memory lv = _levels(d);
        vm.prank(address(prover));
        vm.expectRevert(abi.encodeWithSelector(SpotCheck.BadProof.selector, uint256(0)));
        sc.commit{value: BOND}(Golden.ROOT, d[1], Golden.T, Golden.K, _proof(lv, 0));
        vm.prank(address(prover));
        vm.expectRevert(SpotCheck.BadBond.selector);
        sc.commit{value: BOND - 1}(Golden.ROOT, d[0], Golden.T, Golden.K, _proof(lv, 0));
    }

    function testChallengeWindow() public {
        (uint256 id,,) = _commit();
        uint64 cb = sc.getJob(id).commitBlock;
        vm.roll(uint256(cb) + 2);
        vm.prank(address(challenger));
        vm.expectRevert(SpotCheck.TooEarly.selector);
        sc.challenge{value: CBOND}(id);
        vm.roll(uint256(cb) + sc.CHALLENGE_WINDOW() + 1);
        vm.prank(address(challenger));
        vm.expectRevert(SpotCheck.TooLate.selector);
        sc.challenge{value: CBOND}(id);
    }

    function testNoDoubleWithdrawByReentrancy() public {
        (uint256 id, bytes32[] memory d, bytes32[][] memory lv) = _commit();
        Reenterer r = new Reenterer();
        vm.deal(address(r), 1 ether);
        uint64 cb = sc.getJob(id).commitBlock;
        vm.roll(uint256(cb) + 3);
        vm.setBlockhash(uint256(cb) + 2, Golden.RAND);
        r.challenge{value: CBOND}(sc, id);
        r.arm(sc, id);
        (bytes32[] memory dig, bytes32[][] memory prf) = _opening(d, lv, Golden.steps(), Golden.T);
        sc.respond(id, dig, prf);
        vm.roll(block.number + sc.DISPUTE_WINDOW() + 1);
        uint256 before = address(sc).balance;
        sc.finalize(id);
        require(r.hits() == 1, "paid once");
        require(address(sc).balance == before - BOND - CBOND, "no extra outflow");
    }
}

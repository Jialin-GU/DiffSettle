// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

import {DiffSettle} from "../src/DiffSettle.sol";

/// Minimal cheatcode interface (no forge-std in this project).
interface Cheats {
    function roll(uint256) external;
    function setBlockhash(uint256, bytes32) external;
    function deal(address, uint256) external;
    function prank(address) external;
    function startPrank(address) external;
    function stopPrank() external;
    function expectRevert(bytes4) external;
    function expectRevert(bytes calldata) external;
    function expectRevert() external;
    function blobhashes(bytes32[] calldata) external;
    function getBlobhashes() external view returns (bytes32[] memory);
    function label(address, string calldata) external;
    function toString(uint256) external pure returns (string memory);
    function writeLine(string calldata, string calldata) external;
}

/// A party whose receive() always reverts (e.g. a contract wallet without a payable fallback).
contract Rejecter {
    receive() external payable {
        revert("no ETH accepted");
    }
}

/// Re-enters withdraw() when paid and records how the re-entrant call failed.
contract ReentrantWithdrawer {
    DiffSettle public ds;
    uint256 public hits;
    bytes public reentryError;

    constructor(DiffSettle ds_) {
        ds = ds_;
    }

    function pull() external {
        ds.withdraw();
    }

    receive() external payable {
        hits++;
        if (hits == 1) {
            try ds.withdraw() {} catch (bytes memory err) {
                reentryError = err;
            }
        }
    }
}

/// Sends ETH to `target` without calling it (SELFDESTRUCT still moves the balance after EIP-6780).
contract ForceSender {
    constructor(address payable target) payable {
        selfdestruct(target);
    }
}

/// Shared fixture: one synthetic trajectory with T = 6 steps whose states take one blob each and
/// whose image takes 8 blobs (so every challenged response spans several 6-blob transactions).
abstract contract DSBase {
    Cheats internal constant vm = Cheats(address(uint160(uint256(keccak256("hevm cheat code")))));

    DiffSettle internal ds;
    address internal client = address(0x10C1);
    address internal prover = address(0x10B0);
    address internal alias_ = address(0x10A1); // an address controlled by the prover (A14)
    address internal verifier = address(0x10F1);
    address internal verifier2 = address(0x10F2);
    address internal arbiterAddr = address(0x10AB);
    address internal treasuryAddr = address(0x10EE);

    uint256 internal constant P = 5 ether; // escrowed payment
    uint256 internal constant FEE = 0.05 ether; // arbiter fee budget
    uint256 internal constant B = 1 ether; // prover bond
    uint256 internal constant C = 0.1 ether; // challenge bond
    uint256 internal constant D = 0.2 ether; // dispute bond
    uint256 internal constant BOUNTY = 0.3 ether;

    uint32 internal constant T = 6;
    uint8 internal constant K = 3;
    uint8 internal constant STATE_BLOBS = 1;
    uint8 internal constant IMAGE_BLOBS = 8;
    uint64 internal constant TAU_PASS = 1000;
    uint64 internal constant TAU_FAIL = 5000;
    uint64 internal constant TAU_IMG_PASS = 2e9;
    uint64 internal constant TAU_IMG_FAIL = 4e9;

    bytes32 internal constant JOB = keccak256("fixture job descriptor");
    bytes32 internal constant IMAGE = keccak256("fixture image digest");
    bytes32 internal constant RAND = keccak256("fixture randomness");
    bytes32 internal constant STATE_DESC = keccak256("latent|float32|1,4,64,64|simple31-v1");
    bytes32 internal constant IMAGE_DESC = keccak256("image|uint8|512,512,3|simple31-v1");

    bytes32 internal profileId;
    bytes32 internal root;
    bytes32[] internal leafDigests;
    bytes32[][] internal tree;
    mapping(uint256 => bytes32[]) internal vhOf;
    /// ghost: which blobs of each (job, leaf) an honest delivery put into a transaction's blob list
    mapping(uint256 => mapping(uint256 => uint256)) public supplied;

    function cfg() internal view virtual returns (DiffSettle.Config memory c) {
        c.minProverBond = B;
        c.challengeBond = C;
        c.disputeBond = D;
        c.bounty = BOUNTY;
        c.arbiterFee = FEE;
        c.arbiter = arbiterAddr;
        c.treasury = treasuryAddr;
        c.acceptWindow = 10;
        c.commitWindow = 10;
        c.challengeWindow = 20;
        c.revealWindow = 20;
        c.responseWindow = 10;
        c.disputeWindow = 10;
        c.appealWindow = 10;
        c.arbiterWindow = 10;
        c.retentionMargin = 13108;
    }

    function setUp() public virtual {
        ds = new DiffSettle(cfg());
        address[7] memory who = [client, prover, alias_, verifier, verifier2, arbiterAddr, treasuryAddr];
        for (uint256 i; i < who.length; ++i) {
            vm.deal(who[i], 100 ether);
        }
        profileId = ds.registerProfile(keccak256("fixture calibration"), _tau(true), _tau(false));
        _buildFixture();
    }

    // ------------------------------------------------------------------ fixture
    function _tau(bool pass) internal pure returns (uint64[] memory t) {
        t = new uint64[](T + 2);
        t[0] = 0; // x_T must equal the seed-derived state exactly
        for (uint256 s = 1; s <= T; ++s) {
            t[s] = pass ? TAU_PASS : TAU_FAIL;
        }
        t[T + 1] = pass ? TAU_IMG_PASS : TAU_IMG_FAIL;
    }

    function spec() internal view returns (DiffSettle.JobSpec memory s) {
        s = DiffSettle.JobSpec(JOB, profileId, T, K, STATE_DESC, IMAGE_DESC, STATE_BLOBS, IMAGE_BLOBS);
    }

    function descOf(uint256 leaf) internal pure returns (bytes32) {
        return leaf == T + 2 ? IMAGE_DESC : STATE_DESC;
    }

    function contentOf(uint256 leaf) internal pure returns (bytes32) {
        return leaf == T + 2 ? IMAGE : sha256(abi.encodePacked("content", leaf));
    }

    function lenOf(uint256 leaf) internal pure returns (uint64) {
        return leaf == T + 2 ? 786432 : 65536;
    }

    function _vh(uint256 leaf, uint256 b) internal pure returns (bytes32) {
        return bytes32((uint256(sha256(abi.encodePacked("blob", leaf, b))) >> 8) | (uint256(1) << 248));
    }

    function _buildFixture() internal {
        uint256 n = uint256(T) + 3;
        leafDigests = new bytes32[](n);
        leafDigests[0] = JOB;
        for (uint256 leaf = 1; leaf < n; ++leaf) {
            uint256 nb = leaf == T + 2 ? IMAGE_BLOBS : STATE_BLOBS;
            bytes32[] storage v = vhOf[leaf];
            for (uint256 b; b < nb; ++b) {
                v.push(_vh(leaf, b));
            }
            leafDigests[leaf] = ds.leafV2(uint32(leaf), descOf(leaf), contentOf(leaf), lenOf(leaf), v);
        }
        bytes32[][] memory lv = _levels(leafDigests);
        delete tree;
        for (uint256 l; l < lv.length; ++l) {
            tree.push(lv[l]);
        }
        root = lv[lv.length - 1][0];
    }

    // ------------------------------------------------------------------ Merkle helpers (test only)
    function _levels(bytes32[] memory d) internal pure returns (bytes32[][] memory lv) {
        uint256 size = 1;
        uint256 dep;
        while (size < d.length) {
            size <<= 1;
            dep++;
        }
        lv = new bytes32[][](dep + 1);
        lv[0] = new bytes32[](size);
        for (uint256 i; i < d.length; ++i) {
            lv[0][i] = sha256(abi.encodePacked(bytes1(0x00), d[i]));
        }
        for (uint256 l = 1; l <= dep; ++l) {
            lv[l] = new bytes32[](lv[l - 1].length / 2);
            for (uint256 i; i < lv[l].length; ++i) {
                lv[l][i] = sha256(abi.encodePacked(bytes1(0x01), lv[l - 1][2 * i], lv[l - 1][2 * i + 1]));
            }
        }
    }

    function _proofFrom(bytes32[][] memory lv, uint256 idx) internal pure returns (bytes32[] memory p) {
        p = new bytes32[](lv.length - 1);
        for (uint256 l; l + 1 < lv.length; ++l) {
            p[l] = lv[l][idx ^ 1];
            idx >>= 1;
        }
    }

    function _proof(uint256 idx) internal view returns (bytes32[] memory p) {
        p = new bytes32[](tree.length - 1);
        for (uint256 l; l + 1 < tree.length; ++l) {
            p[l] = tree[l][idx ^ 1];
            idx >>= 1;
        }
    }

    // ------------------------------------------------------------------ lifecycle helpers
    function _post() internal returns (uint256 id) {
        vm.prank(client);
        id = ds.postJob{value: P + FEE}(spec());
    }

    function _accept(uint256 id, address who) internal {
        vm.prank(who);
        ds.accept{value: B}(id);
    }

    function _commit(uint256 id, address who) internal {
        vm.prank(who);
        ds.commit(id, root, IMAGE, _proof(0));
    }

    function _committed() internal returns (uint256 id) {
        id = _post();
        _accept(id, prover);
        _commit(id, prover);
    }

    /// challenge, wait for the randomness block, reveal (by an unrelated keeper)
    function _challenge(uint256 id, address who) internal returns (uint32[] memory steps) {
        vm.prank(who);
        ds.challenge{value: C}(id);
        steps = _reveal(id, RAND);
    }

    function _reveal(uint256 id, bytes32 rand) internal returns (uint32[] memory steps) {
        uint256 cb = ds.getJob(id).challengeBlock;
        if (block.number <= cb + 2) vm.roll(cb + 3);
        vm.setBlockhash(cb + 2, rand);
        vm.prank(address(0xBEEF));
        steps = ds.reveal(id);
    }

    function _item(uint256 leaf, uint256 start, uint256 len, uint256 txIndex)
        internal
        view
        returns (DiffSettle.Item memory it)
    {
        it.leaf = uint32(leaf);
        it.chunkStart = uint32(start);
        it.chunkLen = uint32(len);
        it.txBlobIndex = uint32(txIndex);
        it.descriptorHash = descOf(leaf);
        it.contentDigest = contentOf(leaf);
        it.byteLength = lenOf(leaf);
        it.vhashes = vhOf[leaf];
        it.proof = _proof(leaf);
    }

    function _required(uint256 id) internal view returns (uint256[] memory leaves) {
        uint256 mask = ds.getJob(id).requiredMask;
        uint256 cnt;
        for (uint256 l; l < 256; ++l) {
            if ((mask >> l) & 1 == 1) cnt++;
        }
        leaves = new uint256[](cnt);
        cnt = 0;
        for (uint256 l; l < 256; ++l) {
            if ((mask >> l) & 1 == 1) leaves[cnt++] = l;
        }
    }

    /// Deliver the given leaves, filling transactions of at most 6 blobs (objects split across
    /// transactions when they do not fit). Returns the number of transactions used.
    function _deliver(uint256 id, uint256[] memory leaves) internal returns (uint256 txs) {
        DiffSettle.Item[] memory buf = new DiffSettle.Item[](leaves.length + 4);
        bytes32[] memory hashes = new bytes32[](6);
        uint256 nItems;
        uint256 used;
        for (uint256 i; i < leaves.length; ++i) {
            uint256 leaf = leaves[i];
            uint256 nb = vhOf[leaf].length;
            uint256 start;
            while (start < nb) {
                if (used == 6) {
                    _sendTx(id, buf, nItems, hashes, used);
                    txs++;
                    nItems = 0;
                    used = 0;
                }
                uint256 take = nb - start < 6 - used ? nb - start : 6 - used;
                buf[nItems++] = _item(leaf, start, take, used);
                for (uint256 b; b < take; ++b) {
                    hashes[used + b] = vhOf[leaf][start + b];
                }
                used += take;
                start += take;
            }
        }
        if (nItems != 0) {
            _sendTx(id, buf, nItems, hashes, used);
            txs++;
        }
    }

    function _sendTx(uint256 id, DiffSettle.Item[] memory buf, uint256 nItems, bytes32[] memory hashes, uint256 nb)
        internal
    {
        DiffSettle.Item[] memory items = new DiffSettle.Item[](nItems);
        for (uint256 i; i < nItems; ++i) {
            items[i] = buf[i];
            supplied[id][buf[i].leaf] |= ((uint256(1) << buf[i].chunkLen) - 1) << buf[i].chunkStart;
        }
        bytes32[] memory h = new bytes32[](nb);
        for (uint256 b; b < nb; ++b) {
            h[b] = hashes[b];
        }
        vm.blobhashes(h);
        vm.prank(prover);
        ds.deliver(id, items);
    }

    function _deliverAll(uint256 id) internal returns (uint256 txs) {
        txs = _deliver(id, _required(id));
    }

    /// Committed, challenged by `who`, revealed, and the full evidence delivered.
    function _responded(address challenger) internal returns (uint256 id, uint32[] memory steps) {
        id = _committed();
        steps = _challenge(id, challenger);
        _deliverAll(id);
        require(ds.getJob(id).stage == DiffSettle.Stage.Responded, "evidence complete");
    }

    function _report(uint256 id, address who, uint16 check, uint64 residual, uint256 value)
        internal
        returns (DiffSettle.Verdict)
    {
        vm.prank(who);
        return ds.report{value: value}(id, check, residual);
    }

    /// ascending checks of a job: 0, challenged steps, T + 1
    function _checks(uint32[] memory steps) internal pure returns (uint256[] memory c) {
        c = new uint256[](steps.length + 2);
        uint256 n;
        c[n++] = 0;
        for (uint256 s = 1; s <= T; ++s) {
            for (uint256 i; i < steps.length; ++i) {
                if (steps[i] == s) c[n++] = s;
            }
        }
        c[n++] = T + 1;
    }

    function _residuals(uint32[] memory steps, uint64 stepValue, uint256 failCheck, uint64 failValue)
        internal
        pure
        returns (uint64[] memory r)
    {
        uint256[] memory c = _checks(steps);
        r = new uint64[](c.length);
        for (uint256 i; i < c.length; ++i) {
            r[i] = c[i] == 0 ? 0 : (c[i] == T + 1 ? 1e8 : stepValue);
            if (c[i] == failCheck) r[i] = failValue;
        }
    }

    function _arbitrate(uint256 id, uint64[] memory r) internal {
        vm.prank(arbiterAddr);
        ds.arbitrate(id, r);
    }

    function _skip(uint256 blocks) internal {
        vm.roll(block.number + blocks);
    }

    function _pastDeadline(uint256 id) internal {
        vm.roll(uint256(ds.getJob(id).deadline) + 1);
    }

    function _solvent() internal view {
        require(address(ds).balance >= ds.totalLiabilities(), "balance >= liabilities");
    }

    function _eq(uint32[] memory a, uint32[] memory b) internal pure returns (bool) {
        if (a.length != b.length) return false;
        for (uint256 i; i < a.length; ++i) {
            if (a[i] != b[i]) return false;
        }
        return true;
    }
}

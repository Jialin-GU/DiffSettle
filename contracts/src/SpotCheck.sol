// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @title SpotCheck: commit / challenge / respond registry for diffusion trajectories (pilot)
/// @notice The prover commits the Merkle root over (job, x_T, x_1..x_T states, image) with a bond.
///         Randomness fixed RANDOMNESS_DELAY blocks after the commit selects k steps; the prover must
///         open the two states around each selected step plus x_T, the final latent and the image.
///         Numerical re-execution happens off-chain; a mismatch is raised as a dispute that an
///         arbiter (a committee in the full design) settles, slashing the losing side's bond.
/// @dev Byte layouts mirror vgen/spec.py (sha256, 0x00 leaf / 0x01 node prefixes, zero padding,
///      challenge index = 1 + sha256(rand || root || uint32 counter) mod T, distinct).
contract SpotCheck {
    enum Status {
        None,
        Committed,
        Challenged,
        Responded,
        Disputed,
        Closed
    }

    struct Job {
        address prover;
        uint64 commitBlock;
        uint64 deadline; // response or dispute deadline, depending on status
        uint32 numSteps;
        uint8 k;
        Status status;
        bytes32 root;
        bytes32 jobHash;
        bytes32 rand;
        address challenger;
        address disputer;
        uint256 bond;
        uint256 counterBond;
    }

    uint256 public constant RANDOMNESS_DELAY = 2;
    uint256 public constant RESPONSE_WINDOW = 50;
    uint256 public constant DISPUTE_WINDOW = 50;
    uint256 public constant CHALLENGE_WINDOW = 200; // must stay < 256 - RANDOMNESS_DELAY (blockhash range)

    uint256 public immutable minBond;
    uint256 public immutable challengeBond;
    address public immutable arbiter;

    uint256 public nextId;
    mapping(uint256 => Job) internal jobs;

    function getJob(uint256 id) external view returns (Job memory) {
        return jobs[id];
    }

    event Committed(uint256 indexed id, address indexed prover, bytes32 root, bytes32 jobHash, uint32 numSteps);
    event Challenged(uint256 indexed id, address indexed challenger, bytes32 rand, uint32[] steps);
    event Responded(uint256 indexed id, bytes32[] digests);
    event Disputed(uint256 indexed id, address indexed disputer, uint32 step);
    event Settled(uint256 indexed id, bool proverAtFault, address beneficiary, uint256 amount);

    error BadState();
    error BadBond();
    error TooEarly();
    error TooLate();
    error BadProof(uint256 leaf);
    error NotArbiter();

    constructor(uint256 minBond_, uint256 challengeBond_, address arbiter_) {
        minBond = minBond_;
        challengeBond = challengeBond_;
        arbiter = arbiter_;
    }

    // -----------------------------------------------------------------------------------------
    // Prover
    // -----------------------------------------------------------------------------------------
    function commit(bytes32 root, bytes32 jobHash, uint32 numSteps, uint8 k, bytes32[] calldata jobProof)
        external
        payable
        returns (uint256 id)
    {
        if (msg.value < minBond) revert BadBond();
        if (numSteps == 0 || k == 0) revert BadState();
        if (!verifyProof(root, jobHash, 0, uint256(numSteps) + 3, jobProof)) revert BadProof(0);
        id = nextId++;
        Job storage j = jobs[id];
        j.prover = msg.sender;
        j.commitBlock = uint64(block.number);
        j.numSteps = numSteps;
        j.k = k;
        j.status = Status.Committed;
        j.root = root;
        j.jobHash = jobHash;
        j.bond = msg.value;
        emit Committed(id, msg.sender, root, jobHash, numSteps);
    }

    /// @param digests leaf digests in canonical order: for each challenged step s (in challenge order)
    ///        state s-1 (leaf s) then state s (leaf s+1); then x_T (leaf 1), final latent (leaf T+1), image (leaf T+2).
    function respond(uint256 id, bytes32[] calldata digests, bytes32[][] calldata proofs) external {
        Job storage j = jobs[id];
        if (j.status != Status.Challenged) revert BadState();
        if (block.number > j.deadline) revert TooLate();
        uint32[] memory steps = challengeSteps(j.rand, j.root, j.numSteps, j.k);
        uint256 m = 2 * steps.length + 3;
        if (digests.length != m || proofs.length != m) revert BadState();
        uint256 n = uint256(j.numSteps) + 3;
        for (uint256 i; i < m; ++i) {
            uint256 leaf;
            if (i < 2 * steps.length) leaf = uint256(steps[i / 2]) + (i % 2);
            else if (i == m - 3) leaf = 1;
            else if (i == m - 2) leaf = uint256(j.numSteps) + 1;
            else leaf = uint256(j.numSteps) + 2;
            if (!verifyProof(j.root, digests[i], leaf, n, proofs[i])) revert BadProof(leaf);
        }
        j.status = Status.Responded;
        j.deadline = uint64(block.number + DISPUTE_WINDOW);
        emit Responded(id, digests);
    }

    // -----------------------------------------------------------------------------------------
    // Challenger / verifiers
    // -----------------------------------------------------------------------------------------
    function challenge(uint256 id) external payable returns (uint32[] memory steps) {
        Job storage j = jobs[id];
        if (j.status != Status.Committed) revert BadState();
        if (msg.value < challengeBond) revert BadBond();
        uint256 rb = uint256(j.commitBlock) + RANDOMNESS_DELAY;
        if (block.number <= rb) revert TooEarly();
        if (block.number > uint256(j.commitBlock) + CHALLENGE_WINDOW) revert TooLate();
        j.rand = blockhash(rb);
        j.challenger = msg.sender;
        j.counterBond = msg.value;
        j.status = Status.Challenged;
        j.deadline = uint64(block.number + RESPONSE_WINDOW);
        steps = challengeSteps(j.rand, j.root, j.numSteps, j.k);
        emit Challenged(id, msg.sender, j.rand, steps);
    }

    /// @notice An off-chain re-execution of `step` from the opened states exceeded the tolerance.
    function dispute(uint256 id, uint32 step) external payable {
        Job storage j = jobs[id];
        if (j.status != Status.Responded) revert BadState();
        if (block.number > j.deadline) revert TooLate();
        if (msg.value < challengeBond) revert BadBond();
        j.status = Status.Disputed;
        j.disputer = msg.sender;
        j.counterBond += msg.value;
        emit Disputed(id, msg.sender, step);
    }

    function resolve(uint256 id, bool proverAtFault) external {
        if (msg.sender != arbiter) revert NotArbiter();
        Job storage j = jobs[id];
        if (j.status != Status.Disputed) revert BadState();
        uint256 total = j.bond + j.counterBond;
        // pilot payout rule: the winner takes both bonds (burning / committee fees left to the full design)
        _settle(id, j, proverAtFault, proverAtFault ? j.disputer : j.prover, total);
    }

    /// @notice Prover did not open the challenged steps in time: its bond goes to the challenger.
    function timeout(uint256 id) external {
        Job storage j = jobs[id];
        if (j.status != Status.Challenged || block.number <= j.deadline) revert BadState();
        _settle(id, j, true, j.challenger, j.bond + j.counterBond);
    }

    /// @notice Release the bond when nobody challenged in time, or nobody disputed the opening.
    function finalize(uint256 id) external {
        Job storage j = jobs[id];
        bool unchallenged = j.status == Status.Committed && block.number > uint256(j.commitBlock) + CHALLENGE_WINDOW;
        bool undisputed = j.status == Status.Responded && block.number > j.deadline;
        if (!unchallenged && !undisputed) revert BadState();
        // an undisputed opening also returns the challenger's bond (audits are not punished);
        // all state is cleared before any transfer (no re-entrancy window)
        uint256 refund = j.counterBond;
        address challenger = j.challenger;
        _settle(id, j, false, j.prover, j.bond);
        if (undisputed) _pay(challenger, refund);
    }

    // -----------------------------------------------------------------------------------------
    // Pure helpers (mirrored in vgen/spec.py)
    // -----------------------------------------------------------------------------------------
    function challengeSteps(bytes32 rand, bytes32 root, uint32 numSteps, uint8 k)
        public
        pure
        returns (uint32[] memory steps)
    {
        uint256 want = k < numSteps ? k : numSteps;
        steps = new uint32[](want);
        uint256 found;
        for (uint32 counter; found < want; ++counter) {
            uint32 s = uint32(1 + uint256(sha256(abi.encodePacked(rand, root, counter))) % numSteps);
            bool dup;
            for (uint256 i; i < found; ++i) {
                if (steps[i] == s) {
                    dup = true;
                    break;
                }
            }
            if (!dup) steps[found++] = s;
        }
    }

    function verifyProof(bytes32 root, bytes32 digest, uint256 index, uint256 n, bytes32[] calldata proof)
        public
        pure
        returns (bool)
    {
        if (index >= n || proof.length != depth(n)) return false;
        bytes32 node = sha256(abi.encodePacked(bytes1(0x00), digest));
        for (uint256 i; i < proof.length; ++i) {
            node = index & 1 == 0
                ? sha256(abi.encodePacked(bytes1(0x01), node, proof[i]))
                : sha256(abi.encodePacked(bytes1(0x01), proof[i], node));
            index >>= 1;
        }
        return node == root;
    }

    /// @dev bit length of n - 1 (number of levels above the leaves of a zero-padded tree)
    function depth(uint256 n) public pure returns (uint256 d) {
        for (uint256 x = n - 1; x > 0; x >>= 1) ++d;
    }

    // -----------------------------------------------------------------------------------------
    function _settle(uint256 id, Job storage j, bool proverAtFault, address to, uint256 amount) private {
        j.status = Status.Closed;
        j.bond = 0;
        j.counterBond = 0;
        _pay(to, amount);
        emit Settled(id, proverAtFault, to, amount);
    }

    function _pay(address to, uint256 amount) private {
        if (amount == 0) return;
        (bool ok,) = to.call{value: amount}("");
        require(ok, "transfer failed");
    }
}

// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

/// @title DiffSettle: on-chain audit and settlement of outsourced diffusion generation (prototype)
/// @notice Lifecycle of one job (docs/CHAIN_DESIGN.md has the state machine and the threat mapping):
///   postJob   client escrows payment P plus an arbiter fee budget F (= arbiterFee) and fixes the
///             evidence layout: descriptor hash and blob count of a state and of the image
///   accept    a prover bonds B
///   commit    prover commits the Merkle root over the v2 leaves and the image digest
///   challenge anyone, with bond C
///   reveal    anyone, once blockhash(challengeBlock + RANDOMNESS_DELAY) exists: k steps are drawn
///             (the draw is unknown when the challenge is made)
///   deliver   evidence as EIP-4844 blobs, possibly over several transactions, checked with BLOBHASH;
///             complete only when every challenged state, x_T, the final latent and the image arrived
///   report    a verifier's residual for one challenged check (scaled integer), classified with the
///             job's tolerance profile: <= tauPass pass, >= tauFail fail claim, otherwise grey
///   appeal    the prover answers a fail claim; a grey report escalates automatically (once per job)
///   arbitrate the reference arbiter re-checks every challenged check; the final decision uses tauPass
///   Every non-terminal stage has a deadline after which anyone moves the job to a terminal outcome.
///   All payouts are credits withdrawn by their owners (pull payments).
/// @dev Byte layouts mirror vgen/spec.py (Merkle tree, challengeSteps, leafV2, profile id) and
///      vgen/blob.py (blob encoding). The arbiter is a single trusted address in this prototype.
contract DiffSettle {
    // ------------------------------------------------------------------------------------------
    // Types
    // ------------------------------------------------------------------------------------------
    enum Stage {
        None,
        Posted, // escrow locked, waiting for a prover
        Accepted, // prover bonded, waiting for the commitment
        Committed, // root committed, challenge window open
        Challenged, // challenged, waiting for the randomness block and the reveal
        Revealed, // steps drawn, waiting for the evidence blobs
        Responded, // evidence complete, dispute window open
        FailClaimed, // residual >= tauFail reported, appeal window open
        Escalated, // with the reference arbiter (grey report or appeal)
        Closed
    }

    /// @dev Also the attestation status (UNAUDITED_SETTLED / AUDIT_PASSED / APPEAL_PASSED / SLASHED / VOIDED).
    enum Outcome {
        None,
        UnauditedSettled,
        AuditPassed,
        AppealPassed,
        Slashed,
        Voided, // arbiter timeout: every deposit refunded, nobody paid, nobody slashed
        Cancelled // no prover accepted in time (never attested)
    }

    enum Verdict {
        Pass,
        Grey,
        Fail
    }

    struct Config {
        uint256 minProverBond;
        uint256 challengeBond;
        uint256 disputeBond; // >= arbiterFee: a refuted claim can repay the fee it caused
        uint256 bounty; // fixed bounty on top of the claimant's bond; minProverBond - bounty >= arbiterFee
        uint256 arbiterFee; // escrowed per job by the client, spent at most once
        address arbiter;
        address treasury; // receives the slashed remainder (use a burn address to burn)
        uint64 acceptWindow;
        uint64 commitWindow;
        uint64 challengeWindow; // after the commit
        uint64 revealWindow; // after the challenge; < 256 - RANDOMNESS_DELAY (blockhash range)
        uint64 responseWindow; // after the reveal
        uint64 disputeWindow;
        uint64 appealWindow;
        uint64 arbiterWindow;
        uint64 retentionMargin; // >= MIN_RETENTION_MARGIN, inside the blob retention window
    }

    /// @notice What the client fixes when posting: the job digest (leaf 0), the tolerance profile, the
    ///         steps and k, and the evidence layout derived from the job descriptor (vgen.trace.job_layout).
    struct JobSpec {
        bytes32 jobDigest;
        bytes32 profileId;
        uint32 numSteps;
        uint8 k;
        bytes32 stateDesc; // descriptor hash of every latent state ("latent", "float32", shape)
        bytes32 imageDesc; // descriptor hash of the image ("image", "uint8", (8h, 8w, 3))
        uint8 stateBlobs; // blobs per state
        uint8 imageBlobs; // blobs of the image
    }

    struct Job {
        // slot 0
        address client;
        uint32 numSteps;
        uint8 k;
        Stage stage;
        Outcome outcome;
        Verdict claimVerdict;
        uint16 claimCheck;
        bool claimConfirmed; // the arbiter's residual on the claimed check exceeded tauPass
        // slot 1
        address prover;
        uint64 deadline; // deadline of the current stage
        uint8 stateBlobs;
        uint8 imageBlobs;
        // slot 2
        address challenger;
        uint32 commitBlock;
        uint32 challengeBlock;
        // slot 3
        address claimant; // reporter of the active grey / fail claim
        uint64 claimResidual;
        // money, kept in separate buckets per role
        uint128 escrow;
        uint128 feeBudget;
        uint128 proverBond;
        uint128 challengerBond;
        uint128 claimBond;
        uint128 feeSpent;
        // commitments
        bytes32 jobDigest;
        bytes32 profileId;
        bytes32 stateDesc;
        bytes32 imageDesc;
        bytes32 root;
        bytes32 imageDigest;
        bytes32 rand;
        uint256 stepMask; // bit s set <=> step s was challenged
        uint256 requiredMask; // bit l set <=> leaf l must be delivered
        uint256 deliveredMask;
    }

    /// @notice One object (state or image) or a chunk of its blobs carried by the current transaction.
    struct Item {
        uint32 leaf; // Merkle leaf index: 1 + state index, or numSteps + 2 for the image
        uint32 chunkStart; // index of the object's first blob carried here
        uint32 chunkLen; // number of the object's blobs carried here
        uint32 txBlobIndex; // position of that first blob in this transaction's blob list
        bytes32 descriptorHash; // sha256 of the shape / dtype / encoding descriptor
        bytes32 contentDigest; // v1 tensor digest of the raw content (latent_digest / image_digest)
        uint64 byteLength; // raw content bytes
        bytes32[] vhashes; // the object's full ordered list of blob versioned hashes
        bytes32[] proof; // Merkle proof of the leaf
    }

    struct Attestation {
        Outcome outcome;
        uint64 jobId;
        uint64 settledBlock;
    }

    struct Split {
        uint256 toProver;
        uint256 toClient;
        uint256 toChallenger;
        uint256 toClaimant;
        uint256 toTreasury;
    }

    // ------------------------------------------------------------------------------------------
    // Parameters
    // ------------------------------------------------------------------------------------------
    uint256 public constant RANDOMNESS_DELAY = 2;
    uint256 public constant MAX_STEPS = 250; // leaves T + 3 fit in a uint256 mask
    uint256 public constant MAX_K = 64; // bounds reveal / deliver / arbitrate gas (see the gas test)
    uint256 public constant MAX_OBJECT_BLOBS = 64; // 64 blobs ~ 7.9 MB per object
    uint256 public constant BLOB_RETENTION_BLOCKS = 131072; // 4096 epochs x 32 slots, ~18.2 days at 12 s
    uint256 public constant MIN_RETENTION_MARGIN = 13108; // 10% of retention: missed slots, reorgs, download
    uint256 public constant RESIDUAL_SCALE = 1e9; // reported residual = round(value * 1e9)

    uint256 public immutable minProverBond;
    uint256 public immutable challengeBond;
    uint256 public immutable disputeBond;
    uint256 public immutable bounty;
    uint256 public immutable arbiterFee;
    address public immutable arbiter;
    address public immutable treasury;
    uint256 public immutable acceptWindow;
    uint256 public immutable commitWindow;
    uint256 public immutable challengeWindow;
    uint256 public immutable revealWindow;
    uint256 public immutable responseWindow;
    uint256 public immutable disputeWindow;
    uint256 public immutable appealWindow;
    uint256 public immutable arbiterWindow;
    uint256 public immutable retentionMargin;

    // ------------------------------------------------------------------------------------------
    // State
    // ------------------------------------------------------------------------------------------
    uint256 public nextId;
    /// @notice ETH owed by the contract: every bucket of every open job plus every unwithdrawn credit.
    ///         address(this).balance >= totalLiabilities (ETH can be force-sent, never owed).
    uint256 public totalLiabilities;
    mapping(address => uint256) public credit;
    mapping(uint256 => Job) internal jobs;
    mapping(bytes32 => uint64[]) internal tauPassOf;
    mapping(bytes32 => uint64[]) internal tauFailOf;
    /// @notice blobs delivered so far for objects whose blobs span several transactions
    mapping(uint256 => mapping(uint256 => uint256)) public partialMask;
    mapping(bytes32 => mapping(address => Attestation)) internal attestations;
    bool transient locked;

    // ------------------------------------------------------------------------------------------
    // Events and errors
    // ------------------------------------------------------------------------------------------
    event ProfileRegistered(bytes32 indexed profileId, bytes32 metaHash, uint256 numChecks);
    event JobPosted(uint256 indexed id, address indexed client, JobSpec spec, uint256 escrow, uint256 feeBudget);
    event JobAccepted(uint256 indexed id, address indexed prover, uint256 bond);
    event Committed(uint256 indexed id, bytes32 root, bytes32 imageDigest);
    event Challenged(uint256 indexed id, address indexed challenger, uint256 challengeBlock);
    event Revealed(uint256 indexed id, bytes32 rand, uint32[] steps);
    event Delivered(uint256 indexed id, uint32 leaf, uint32 chunkStart, uint32 chunkLen);
    event EvidenceComplete(uint256 indexed id, uint64 disputeDeadline);
    event Reported(uint256 indexed id, address indexed reporter, uint16 check, uint64 residual, Verdict verdict);
    event Escalated(uint256 indexed id, Verdict reason, uint64 arbiterDeadline);
    event Arbitrated(uint256 indexed id, bool pass, bool claimConfirmed, uint64[] residuals);
    event Settled(
        uint256 indexed id,
        Outcome outcome,
        uint256 toProver,
        uint256 toClient,
        uint256 toChallenger,
        uint256 toClaimant,
        uint256 toTreasury
    );
    event Attested(bytes32 indexed imageDigest, address indexed prover, uint256 indexed id, Outcome outcome);
    event Withdrawn(address indexed account, address to, uint256 amount);

    error BadConfig();
    error BadParams();
    error BadValue();
    error BadStage();
    error TooEarly();
    error TooLate();
    error NotClient();
    error NotProver();
    error NotArbiter();
    error UnknownProfile();
    error NoRandomness();
    error BadProof(uint256 leaf);
    error NotRequired(uint256 leaf);
    error BadChunk(uint256 leaf);
    error BadDescriptor(uint256 leaf);
    error BlobMismatch(uint256 leaf, uint256 blob);
    error ImageMismatch();
    error NotChallenged(uint256 check);
    error BadResiduals();
    error NothingToWithdraw();
    error TransferFailed();
    error Reentrancy();

    constructor(Config memory c) {
        if (c.arbiter == address(0) || c.treasury == address(0)) revert BadConfig();
        // the claimant's capped bounty is always smaller than the slashed bond (closes A14), and what is
        // left of the bond after the bounty still repays the arbiter fee
        if (c.bounty >= c.minProverBond || c.minProverBond - c.bounty < c.arbiterFee) revert BadConfig();
        // a refuted claim can always repay the arbiter fee it caused
        if (c.challengeBond == 0 || c.disputeBond == 0 || c.disputeBond < c.arbiterFee) revert BadConfig();
        if (c.acceptWindow == 0 || c.commitWindow == 0 || c.challengeWindow == 0 || c.responseWindow == 0) {
            revert BadConfig();
        }
        if (c.disputeWindow == 0 || c.appealWindow == 0 || c.arbiterWindow == 0) revert BadConfig();
        // the reveal must read blockhash(challengeBlock + delay) while it is still available (256 blocks)
        if (c.revealWindow <= RANDOMNESS_DELAY || c.revealWindow + RANDOMNESS_DELAY >= 256) revert BadConfig();
        // every deadline after the first evidence blob must expire inside the blob retention window
        if (c.retentionMargin < MIN_RETENTION_MARGIN) revert BadConfig();
        if (
            uint256(c.responseWindow) + c.disputeWindow + c.appealWindow + c.arbiterWindow + c.retentionMargin
                > BLOB_RETENTION_BLOCKS
        ) revert BadConfig();
        minProverBond = c.minProverBond;
        challengeBond = c.challengeBond;
        disputeBond = c.disputeBond;
        bounty = c.bounty;
        arbiterFee = c.arbiterFee;
        arbiter = c.arbiter;
        treasury = c.treasury;
        acceptWindow = c.acceptWindow;
        commitWindow = c.commitWindow;
        challengeWindow = c.challengeWindow;
        revealWindow = c.revealWindow;
        responseWindow = c.responseWindow;
        disputeWindow = c.disputeWindow;
        appealWindow = c.appealWindow;
        arbiterWindow = c.arbiterWindow;
        retentionMargin = c.retentionMargin;
    }

    // ------------------------------------------------------------------------------------------
    // Tolerance profiles (content-addressed, immutable once registered)
    // ------------------------------------------------------------------------------------------
    /// @param metaHash hash of the calibration data / version the thresholds were derived from
    /// @param tauPass  per check: index 0 = x_T check, 1..T = steps, T + 1 = image (VAE decode) check
    function registerProfile(bytes32 metaHash, uint64[] calldata tauPass, uint64[] calldata tauFail)
        external
        returns (bytes32 id)
    {
        uint256 n = tauPass.length;
        if (n < 3 || n > MAX_STEPS + 2 || tauFail.length != n) revert BadParams();
        for (uint256 i; i < n; ++i) {
            if (tauPass[i] > tauFail[i]) revert BadParams();
        }
        id = profileIdOf(metaHash, tauPass, tauFail);
        if (tauPassOf[id].length == 0) {
            tauPassOf[id] = tauPass;
            tauFailOf[id] = tauFail;
            emit ProfileRegistered(id, metaHash, n);
        }
    }

    function profile(bytes32 id) external view returns (uint64[] memory tauPass, uint64[] memory tauFail) {
        return (tauPassOf[id], tauFailOf[id]);
    }

    // ------------------------------------------------------------------------------------------
    // Task and escrow
    // ------------------------------------------------------------------------------------------
    /// @notice msg.value = escrowed payment + arbiterFee (the fee budget for at most one escalation).
    function postJob(JobSpec calldata s) external payable returns (uint256 id) {
        if (s.numSteps == 0 || s.numSteps > MAX_STEPS || s.k == 0 || s.k > MAX_K) revert BadParams();
        if (s.stateDesc == bytes32(0) || s.imageDesc == bytes32(0)) revert BadParams();
        if (s.stateBlobs == 0 || s.stateBlobs > MAX_OBJECT_BLOBS || s.imageBlobs == 0 || s.imageBlobs > MAX_OBJECT_BLOBS) {
            revert BadParams();
        }
        if (tauPassOf[s.profileId].length != uint256(s.numSteps) + 2) revert UnknownProfile();
        if (msg.value <= arbiterFee || msg.value > type(uint128).max) revert BadValue();
        id = nextId++;
        Job storage j = jobs[id];
        j.client = msg.sender;
        j.numSteps = s.numSteps;
        j.k = s.k;
        j.stage = Stage.Posted;
        j.deadline = uint64(block.number + acceptWindow);
        j.stateBlobs = s.stateBlobs;
        j.imageBlobs = s.imageBlobs;
        j.jobDigest = s.jobDigest;
        j.profileId = s.profileId;
        j.stateDesc = s.stateDesc;
        j.imageDesc = s.imageDesc;
        j.escrow = uint128(msg.value - arbiterFee);
        j.feeBudget = uint128(arbiterFee);
        totalLiabilities += msg.value;
        emit JobPosted(id, msg.sender, s, msg.value - arbiterFee, arbiterFee);
    }

    function cancel(uint256 id) external {
        Job storage j = jobs[id];
        if (j.stage != Stage.Posted) revert BadStage();
        if (msg.sender != j.client) revert NotClient();
        _settleRefund(id, j, Outcome.Cancelled);
    }

    function accept(uint256 id) external payable {
        Job storage j = jobs[id];
        if (j.stage != Stage.Posted) revert BadStage();
        if (block.number > j.deadline) revert TooLate();
        if (msg.value < minProverBond || msg.value > type(uint128).max) revert BadValue();
        j.prover = msg.sender;
        j.proverBond = uint128(msg.value);
        j.stage = Stage.Accepted;
        j.deadline = uint64(block.number + commitWindow);
        totalLiabilities += msg.value;
        emit JobAccepted(id, msg.sender, msg.value);
    }

    // ------------------------------------------------------------------------------------------
    // Commit, challenge, reveal
    // ------------------------------------------------------------------------------------------
    /// @param jobProof Merkle proof that leaf 0 of `root` is the posted job digest (A13)
    function commit(uint256 id, bytes32 root, bytes32 imageDigest, bytes32[] calldata jobProof) external {
        Job storage j = jobs[id];
        if (j.stage != Stage.Accepted) revert BadStage();
        if (msg.sender != j.prover) revert NotProver();
        if (block.number > j.deadline) revert TooLate();
        if (root == bytes32(0) || imageDigest == bytes32(0)) revert BadParams();
        if (!verifyProof(root, j.jobDigest, 0, uint256(j.numSteps) + 3, jobProof)) revert BadProof(0);
        j.root = root;
        j.imageDigest = imageDigest;
        j.commitBlock = uint32(block.number);
        j.stage = Stage.Committed;
        j.deadline = uint64(block.number + challengeWindow);
        emit Committed(id, root, imageDigest);
    }

    /// @notice Open the audit. The steps are drawn later from a block that does not exist yet, so a
    ///         challenger (e.g. the prover's alias) cannot choose to challenge only favourable draws.
    function challenge(uint256 id) external payable {
        Job storage j = jobs[id];
        if (j.stage != Stage.Committed) revert BadStage();
        if (msg.value != challengeBond) revert BadValue();
        if (block.number > j.deadline) revert TooLate();
        j.challenger = msg.sender;
        j.challengerBond = uint128(msg.value);
        j.challengeBlock = uint32(block.number);
        j.stage = Stage.Challenged;
        j.deadline = uint64(block.number + revealWindow);
        totalLiabilities += msg.value;
        emit Challenged(id, msg.sender, block.number);
    }

    /// @notice Anyone draws the k steps from blockhash(challengeBlock + RANDOMNESS_DELAY). Revealing is
    ///         part of the prover's response: if nobody reveals in time, the prover is slashed.
    function reveal(uint256 id) external returns (uint32[] memory steps) {
        Job storage j = jobs[id];
        if (j.stage != Stage.Challenged) revert BadStage();
        uint256 rb = uint256(j.challengeBlock) + RANDOMNESS_DELAY;
        if (block.number <= rb) revert TooEarly();
        if (block.number > j.deadline) revert TooLate();
        bytes32 rand = blockhash(rb);
        if (rand == bytes32(0)) revert NoRandomness();
        uint256 t = j.numSteps;
        steps = challengeSteps(rand, j.root, j.numSteps, j.k);
        uint256 sm;
        uint256 req = (uint256(1) << 1) | (uint256(1) << (t + 1)) | (uint256(1) << (t + 2));
        for (uint256 i; i < steps.length; ++i) {
            uint256 s = steps[i];
            sm |= uint256(1) << s;
            req |= (uint256(1) << s) | (uint256(1) << (s + 1)); // states s-1 and s
        }
        j.rand = rand;
        j.stepMask = sm;
        j.requiredMask = req;
        j.stage = Stage.Revealed;
        j.deadline = uint64(block.number + responseWindow);
        emit Revealed(id, rand, steps);
    }

    // ------------------------------------------------------------------------------------------
    // Evidence via EIP-4844 blobs
    // ------------------------------------------------------------------------------------------
    /// @notice Anyone may deliver (the evidence is checked, not the sender). BLOBHASH(i) only sees the
    ///         blobs of the current transaction, so each item names where its chunk sits in this tx.
    ///         Items for objects that are already complete are skipped.
    function deliver(uint256 id, Item[] calldata items) external {
        Job storage j = jobs[id];
        if (j.stage != Stage.Revealed) revert BadStage();
        if (block.number > j.deadline) revert TooLate();
        uint256 delivered = j.deliveredMask;
        for (uint256 i; i < items.length; ++i) {
            delivered = _deliverItem(id, j, items[i], delivered);
        }
        j.deliveredMask = delivered;
        if (delivered == j.requiredMask) {
            j.stage = Stage.Responded;
            j.deadline = uint64(block.number + disputeWindow);
            emit EvidenceComplete(id, j.deadline);
        }
    }

    function _deliverItem(uint256 id, Job storage j, Item calldata it, uint256 delivered) private returns (uint256) {
        uint256 leaf = it.leaf;
        uint256 n = uint256(j.numSteps) + 3;
        if (leaf >= n || (j.requiredMask >> leaf) & 1 == 0) revert NotRequired(leaf);
        if ((delivered >> leaf) & 1 == 1) return delivered; // already complete: skip
        bool isImage = leaf == n - 1;
        uint256 nb = it.vhashes.length;
        // the layout the client fixed: descriptor (shape, dtype, encoding) and blob count (H1, L4)
        if (it.descriptorHash != (isImage ? j.imageDesc : j.stateDesc)) revert BadDescriptor(leaf);
        if (nb != (isImage ? j.imageBlobs : j.stateBlobs) || it.chunkLen == 0 || uint256(it.chunkStart) + it.chunkLen > nb)
        {
            revert BadChunk(leaf);
        }
        // the image leaf must carry the digest that the attestation is keyed by
        if (isImage && it.contentDigest != j.imageDigest) revert ImageMismatch();
        bytes32 digest = leafV2(it.leaf, it.descriptorHash, it.contentDigest, it.byteLength, it.vhashes);
        if (!verifyProof(j.root, digest, leaf, n, it.proof)) revert BadProof(leaf);
        _checkBlobs(it, leaf);
        uint256 full = (uint256(1) << nb) - 1;
        uint256 got = ((uint256(1) << it.chunkLen) - 1) << it.chunkStart;
        if (got != full) {
            got |= partialMask[id][leaf];
            partialMask[id][leaf] = got;
        }
        emit Delivered(id, it.leaf, it.chunkStart, it.chunkLen);
        return got == full ? delivered | (uint256(1) << leaf) : delivered;
    }

    /// @dev BLOBHASH(i) returns the i-th versioned hash of the current transaction, zero if out of range.
    function _checkBlobs(Item calldata it, uint256 leaf) private view {
        uint256 start = it.chunkStart;
        uint256 first = it.txBlobIndex;
        for (uint256 b; b < it.chunkLen; ++b) {
            bytes32 h = blobhash(first + b);
            if (h == bytes32(0) || h != it.vhashes[start + b]) revert BlobMismatch(leaf, start + b);
        }
    }

    // ------------------------------------------------------------------------------------------
    // Three-state adjudication
    // ------------------------------------------------------------------------------------------
    /// @param check 0 = x_T check, s = challenged step s, numSteps + 1 = image check
    /// @param residual round(residual * RESIDUAL_SCALE) in the unit of the profile entry
    /// @dev A pass report carries no bond and changes nothing. A grey or fail report carries exactly
    ///      disputeBond; only one claim per job (the arbiter then re-checks every challenged check).
    function report(uint256 id, uint16 check, uint64 residual) external payable returns (Verdict v) {
        Job storage j = jobs[id];
        if (j.stage != Stage.Responded) revert BadStage();
        if (block.number > j.deadline) revert TooLate();
        uint256 t = j.numSteps;
        if (!(check == 0 || check == t + 1 || (check <= t && (j.stepMask >> check) & 1 == 1))) {
            revert NotChallenged(check);
        }
        bytes32 pid = j.profileId;
        if (residual <= tauPassOf[pid][check]) {
            if (msg.value != 0) revert BadValue();
            emit Reported(id, msg.sender, check, residual, Verdict.Pass);
            return Verdict.Pass;
        }
        if (msg.value != disputeBond) revert BadValue();
        v = residual >= tauFailOf[pid][check] ? Verdict.Fail : Verdict.Grey;
        j.claimant = msg.sender;
        j.claimBond = uint128(msg.value);
        j.claimCheck = check;
        j.claimResidual = residual;
        j.claimVerdict = v;
        totalLiabilities += msg.value;
        emit Reported(id, msg.sender, check, residual, v);
        if (v == Verdict.Fail) {
            j.stage = Stage.FailClaimed;
            j.deadline = uint64(block.number + appealWindow);
        } else {
            _escalate(id, j, Verdict.Grey);
        }
    }

    function appeal(uint256 id) external {
        Job storage j = jobs[id];
        if (j.stage != Stage.FailClaimed) revert BadStage();
        if (msg.sender != j.prover) revert NotProver();
        if (block.number > j.deadline) revert TooLate();
        _escalate(id, j, Verdict.Fail);
    }

    /// @param residuals the arbiter's residual for every challenged check, in ascending check order
    ///        (0, challenged steps ascending, numSteps + 1). Pass iff every residual <= tauPass. The
    ///        claim is confirmed iff the residual of the claimed check exceeds tauPass.
    function arbitrate(uint256 id, uint64[] calldata residuals) external {
        if (msg.sender != arbiter) revert NotArbiter();
        Job storage j = jobs[id];
        if (j.stage != Stage.Escalated) revert BadStage();
        if (block.number > j.deadline) revert TooLate();
        uint64[] storage tp = tauPassOf[j.profileId];
        uint256 t = j.numSteps;
        uint256 sm = j.stepMask | 1 | (uint256(1) << (t + 1));
        uint256 claimed = j.claimCheck;
        bool pass = true;
        bool confirmed;
        uint256 idx;
        for (uint256 c; c <= t + 1; ++c) {
            if ((sm >> c) & 1 == 1) {
                if (idx >= residuals.length) revert BadResiduals();
                if (residuals[idx] > tp[c]) {
                    pass = false;
                    if (c == claimed) confirmed = true;
                }
                ++idx;
            }
        }
        if (idx != residuals.length) revert BadResiduals();
        j.claimConfirmed = confirmed;
        // the arbiter is paid from the job's fee budget (exactly one escalation per job)
        uint256 fee = j.feeBudget;
        j.feeBudget = 0;
        j.feeSpent = uint128(fee);
        if (fee != 0) credit[arbiter] += fee;
        emit Arbitrated(id, pass, confirmed, residuals);
        if (pass) _settleSuccess(id, j, Outcome.AppealPassed);
        else _settleSlash(id, j, false, confirmed);
    }

    // ------------------------------------------------------------------------------------------
    // Exits
    // ------------------------------------------------------------------------------------------
    /// @notice Successful close: unchallenged after the challenge window, or undisputed evidence
    ///         after the dispute window.
    function finalize(uint256 id) external {
        Job storage j = jobs[id];
        Stage st = j.stage;
        if (st != Stage.Committed && st != Stage.Responded) revert BadStage();
        if (block.number <= j.deadline) revert TooEarly();
        _settleSuccess(id, j, st == Stage.Committed ? Outcome.UnauditedSettled : Outcome.AuditPassed);
    }

    /// @notice Deadline exits of the other non-terminal stages:
    ///   Posted              no prover accepted       -> refund the client
    ///   Accepted            no commitment            -> slash (no claimant: bond to treasury)
    ///   Challenged/Revealed not revealed / evidence incomplete -> slash, challenger is the claimant
    ///   FailClaimed         fail claim not appealed  -> slash, reporter is the claimant
    ///   Escalated           arbiter silent           -> void: every deposit refunded, nobody paid or slashed
    function timeout(uint256 id) external {
        Job storage j = jobs[id];
        Stage st = j.stage;
        if (st == Stage.None || st == Stage.Committed || st == Stage.Responded || st == Stage.Closed) {
            revert BadStage();
        }
        if (block.number <= j.deadline) revert TooEarly();
        if (st == Stage.Posted) _settleRefund(id, j, Outcome.Cancelled);
        else if (st == Stage.Accepted) _settleSlash(id, j, false, false);
        else if (st == Stage.Challenged || st == Stage.Revealed) _settleSlash(id, j, true, false);
        else if (st == Stage.FailClaimed) _settleSlash(id, j, false, true);
        else _settleRefund(id, j, Outcome.Voided);
    }

    // ------------------------------------------------------------------------------------------
    // Pull payments
    // ------------------------------------------------------------------------------------------
    function withdraw() external {
        _withdraw(payable(msg.sender));
    }

    /// @notice For accounts that cannot receive ETH themselves.
    function withdrawTo(address payable to) external {
        _withdraw(to);
    }

    function _withdraw(address payable to) private {
        if (locked) revert Reentrancy();
        locked = true;
        uint256 amount = credit[msg.sender];
        if (amount == 0) revert NothingToWithdraw();
        credit[msg.sender] = 0;
        totalLiabilities -= amount;
        (bool ok,) = to.call{value: amount}("");
        if (!ok) revert TransferFailed();
        locked = false;
        emit Withdrawn(msg.sender, to, amount);
    }

    // ------------------------------------------------------------------------------------------
    // Views
    // ------------------------------------------------------------------------------------------
    function getJob(uint256 id) external view returns (Job memory) {
        return jobs[id];
    }

    function attestationOf(bytes32 imageDigest, address prover) external view returns (Attestation memory) {
        return attestations[imageDigest][prover];
    }

    // ------------------------------------------------------------------------------------------
    // Pure helpers (mirrored in vgen/spec.py)
    // ------------------------------------------------------------------------------------------
    /// @notice sha256("VGEN-v2|leaf" || u32 leaf || descriptorHash || contentDigest || u64 byteLength
    ///         || u32 nBlobs || versioned hashes)
    function leafV2(
        uint32 leaf,
        bytes32 descriptorHash,
        bytes32 contentDigest,
        uint64 byteLength,
        bytes32[] calldata vhashes
    ) public pure returns (bytes32) {
        return sha256(
            abi.encodePacked(
                bytes12("VGEN-v2|leaf"), leaf, descriptorHash, contentDigest, byteLength, uint32(vhashes.length), vhashes
            )
        );
    }

    /// @notice sha256("VGEN-v2|profile" || metaHash || u32 n || tauPass (32-byte words) || tauFail (32-byte words))
    function profileIdOf(bytes32 metaHash, uint64[] calldata tauPass, uint64[] calldata tauFail)
        public
        pure
        returns (bytes32)
    {
        return sha256(abi.encodePacked(bytes15("VGEN-v2|profile"), metaHash, uint32(tauPass.length), tauPass, tauFail));
    }

    /// @notice k distinct 1-based steps from sha256(rand || root || uint32 counter); output identical to
    ///         the SpotCheck v1 rule (duplicates are now found with a bitmask). numSteps <= 255.
    function challengeSteps(bytes32 rand, bytes32 root, uint32 numSteps, uint8 k)
        public
        pure
        returns (uint32[] memory steps)
    {
        if (numSteps == 0 || numSteps > 255) revert BadParams();
        uint256 want = k < numSteps ? k : numSteps;
        steps = new uint32[](want);
        uint256 seen;
        uint256 found;
        for (uint32 counter; found < want; ++counter) {
            uint256 s = 1 + uint256(sha256(abi.encodePacked(rand, root, counter))) % numSteps;
            if ((seen >> s) & 1 == 0) {
                seen |= uint256(1) << s;
                steps[found++] = uint32(s);
            }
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

    /// @dev bit length of n - 1 (levels above the leaves of the zero-padded tree)
    function depth(uint256 n) public pure returns (uint256 d) {
        for (uint256 x = n - 1; x > 0; x >>= 1) ++d;
    }

    // ------------------------------------------------------------------------------------------
    // Settlement internals: every bucket of the job is moved into credits exactly once
    // ------------------------------------------------------------------------------------------
    function _escalate(uint256 id, Job storage j, Verdict reason) private {
        j.stage = Stage.Escalated;
        j.deadline = uint64(block.number + arbiterWindow);
        emit Escalated(id, reason, j.deadline);
    }

    function _settleSuccess(uint256 id, Job storage j, Outcome outcome) private {
        Split memory s;
        s.toProver = uint256(j.escrow) + j.proverBond;
        s.toChallenger = j.challengerBond;
        s.toClient = j.feeBudget; // unspent fee budget
        uint256 cb = j.claimBond;
        if (cb != 0) {
            // a refuted claim (the arbiter passed every check) repays the arbiter fee it caused out of its
            // bond; the rest goes to the prover for a fail claim, back to the reporter for a grey report
            uint256 repay = j.feeSpent < cb ? j.feeSpent : cb;
            s.toClient += repay;
            if (j.claimVerdict == Verdict.Fail) s.toProver += cb - repay;
            else s.toClaimant = cb - repay;
        }
        _finish(id, j, outcome, s);
    }

    /// @param challengerClaims the challenger is the claimant (randomness not revealed / evidence missing)
    /// @param reporterBounty   the reporter earns the bounty (unappealed fail claim, or a claim the
    ///                         arbiter confirmed); otherwise it only gets its bond back
    function _settleSlash(uint256 id, Job storage j, bool challengerClaims, bool reporterBounty) private {
        Split memory s;
        uint256 bond = j.proverBond;
        uint256 paid = bounty < bond ? bounty : bond;
        uint256 rest = bond;
        s.toChallenger = j.challengerBond;
        if (challengerClaims) {
            s.toChallenger += paid;
            rest -= paid;
        } else if (j.claimant != address(0)) {
            s.toClaimant = j.claimBond;
            if (reporterBounty) {
                s.toClaimant += paid;
                rest -= paid;
            }
        }
        uint256 repay = j.feeSpent < rest ? j.feeSpent : rest; // arbiter fee back to the client
        rest -= repay;
        s.toClient = uint256(j.escrow) + j.feeBudget + repay; // escrow always back to the client
        s.toTreasury = rest;
        _finish(id, j, Outcome.Slashed, s);
    }

    /// @dev Cancelled (no prover) or Voided (arbiter timeout): every deposit back to its owner.
    function _settleRefund(uint256 id, Job storage j, Outcome outcome) private {
        Split memory s;
        s.toProver = j.proverBond;
        s.toChallenger = j.challengerBond;
        s.toClaimant = j.claimBond;
        s.toClient = uint256(j.escrow) + j.feeBudget;
        _finish(id, j, outcome, s);
    }

    function _finish(uint256 id, Job storage j, Outcome outcome, Split memory s) private {
        j.stage = Stage.Closed;
        j.outcome = outcome;
        j.escrow = 0;
        j.feeBudget = 0;
        j.proverBond = 0;
        j.challengerBond = 0;
        j.claimBond = 0;
        _credit(j.prover, s.toProver);
        _credit(j.client, s.toClient);
        _credit(j.challenger, s.toChallenger);
        _credit(j.claimant, s.toClaimant);
        _credit(treasury, s.toTreasury);
        emit Settled(id, outcome, s.toProver, s.toClient, s.toChallenger, s.toClaimant, s.toTreasury);
        if (j.imageDigest != bytes32(0)) {
            // monotone record: SLASHED overrides everything, an audited pass overrides an unaudited or
            // voided one; equal ranks keep the first settlement
            Attestation storage a = attestations[j.imageDigest][j.prover];
            if (_rank(outcome) > _rank(a.outcome)) {
                a.outcome = outcome;
                a.jobId = uint64(id);
                a.settledBlock = uint64(block.number);
            }
            emit Attested(j.imageDigest, j.prover, id, outcome);
        }
    }

    function _rank(Outcome o) private pure returns (uint256) {
        if (o == Outcome.Slashed) return 3;
        if (o == Outcome.AuditPassed || o == Outcome.AppealPassed) return 2;
        if (o == Outcome.UnauditedSettled || o == Outcome.Voided) return 1;
        return 0;
    }

    function _credit(address to, uint256 amount) private {
        if (amount != 0) credit[to] += amount;
    }
}

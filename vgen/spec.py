"""Protocol-level primitives: canonical digests, Merkle tree, seed-derived noise, challenge selection.

Everything here is pure numpy/hashlib so that a verifier never depends on a deep-learning
framework to reproduce commitments. The byte layouts are mirrored in contracts/src/SpotCheck.sol;
tests/test_spec.py pins golden vectors that the Solidity tests check as well.

Leaf layout of one generation job with T denoising steps (T + 3 leaves):
    leaf 0        job descriptor digest (model hashes, prompt, seed, sampler, steps, CFG, ...)
    leaf 1 + i    latent state i, i = 0..T (state 0 = x_T, state T = final clean latent)
    leaf T + 2    digest of the delivered image (uint8 HxWx3)
Denoising step s (1-based) maps state s-1 to state s, so checking step s opens leaves s and s+1.
"""
from __future__ import annotations

import hashlib
import json
import sys

import numpy as np

assert sys.byteorder == "little", "canonical byte layout assumes a little-endian host"

LEAF_PREFIX = b"\x00"
NODE_PREFIX = b"\x01"
ZERO32 = b"\x00" * 32
JOB_LEAF = 0


def sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


# ---------------------------------------------------------------------------------------------
# Canonical digests
# ---------------------------------------------------------------------------------------------
def tensor_digest(arr: np.ndarray, kind: str) -> bytes:
    """SHA-256 over a header (kind, dtype, shape) and the C-order little-endian bytes."""
    a = np.ascontiguousarray(arr)
    if a.dtype.byteorder == ">":
        raise ValueError("big-endian arrays are not canonical")
    header = f"VGEN-v1|{kind}|{a.dtype.name}|{','.join(map(str, a.shape))}|".encode()
    return sha256(header + a.tobytes(order="C"))


def latent_digest(latent: np.ndarray) -> bytes:
    if latent.dtype != np.float32:
        raise ValueError("committed latents must be float32")
    return tensor_digest(latent, "latent")


def image_digest(image: np.ndarray) -> bytes:
    if image.dtype != np.uint8 or image.ndim != 3:
        raise ValueError("committed images must be uint8 HxWxC")
    return tensor_digest(image, "image")


def job_digest(job: dict) -> bytes:
    blob = json.dumps(job, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return sha256(b"VGEN-v1|job|" + blob)


def state_leaf(i: int) -> int:
    return 1 + i


def image_leaf(num_steps: int) -> int:
    return num_steps + 2


def num_leaves(num_steps: int) -> int:
    return num_steps + 3


# ---------------------------------------------------------------------------------------------
# Merkle tree (domain-separated leaves/nodes, zero-padded to a power of two)
# ---------------------------------------------------------------------------------------------
def leaf_node(digest: bytes) -> bytes:
    return sha256(LEAF_PREFIX + digest)


def inner_node(left: bytes, right: bytes) -> bytes:
    return sha256(NODE_PREFIX + left + right)


def tree_depth(n: int) -> int:
    return (n - 1).bit_length()


class MerkleTree:
    def __init__(self, digests: list[bytes]):
        if not digests:
            raise ValueError("empty tree")
        if any(len(d) != 32 for d in digests):
            raise ValueError("digests must be 32 bytes")
        self.n = len(digests)
        level = [leaf_node(d) for d in digests] + [ZERO32] * ((1 << tree_depth(self.n)) - self.n)
        self.levels = [level]
        while len(level) > 1:
            level = [inner_node(level[i], level[i + 1]) for i in range(0, len(level), 2)]
            self.levels.append(level)
        self.root = level[0]

    def proof(self, index: int) -> list[bytes]:
        if not 0 <= index < self.n:
            raise IndexError(index)
        siblings = []
        for level in self.levels[:-1]:
            siblings.append(level[index ^ 1])
            index >>= 1
        return siblings


def verify_proof(root: bytes, digest: bytes, index: int, n: int, siblings: list[bytes]) -> bool:
    if not 0 <= index < n or len(siblings) != tree_depth(n):
        return False
    node = leaf_node(digest)
    for sib in siblings:
        node = inner_node(node, sib) if index & 1 == 0 else inner_node(sib, node)
        index >>= 1
    return node == root


# ---------------------------------------------------------------------------------------------
# Seed-derived Gaussian noise: SHAKE-256 counter stream + Box-Muller (framework independent,
# random access per step, so a verifier can regenerate the noise of one step in isolation).
# ---------------------------------------------------------------------------------------------
def derive_gaussian(seed: int, tag: str, index: int, shape: tuple[int, ...]) -> np.ndarray:
    n = int(np.prod(shape))
    m = n + (n & 1)
    key = f"VGEN-v1|noise|{seed}|{tag}|{index}|{','.join(map(str, shape))}".encode()
    u = np.frombuffer(hashlib.shake_256(key).digest(4 * m), dtype="<u4").astype(np.float64)
    u = (u + 0.5) * (1.0 / 4294967296.0)
    r = np.sqrt(-2.0 * np.log(u[0::2]))
    theta = 2.0 * np.pi * u[1::2]
    z = np.empty(m, dtype=np.float64)
    z[0::2] = r * np.cos(theta)
    z[1::2] = r * np.sin(theta)
    return z[:n].reshape(shape).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# Challenge selection from post-commit randomness (mirrors SpotCheck.sol::challengeSteps)
# ---------------------------------------------------------------------------------------------
def challenge_steps(rand: bytes, root: bytes, num_steps: int, k: int) -> list[int]:
    """k distinct 1-based step indices derived from sha256(rand || root || uint32 counter)."""
    if len(rand) != 32 or len(root) != 32:
        raise ValueError("rand and root must be 32 bytes")
    k = min(k, num_steps)
    steps: list[int] = []
    counter = 0
    while len(steps) < k:
        h = sha256(rand + root + counter.to_bytes(4, "big"))
        s = 1 + int.from_bytes(h, "big") % num_steps
        if s not in steps:
            steps.append(s)
        counter += 1
    return steps


# ---------------------------------------------------------------------------------------------
# Leaf v2: evidence published as EIP-4844 blobs (mirrors contracts/src/DiffSettle.sol)
#   leaf 0        job descriptor digest (unchanged)
#   leaf 1 + i    state i, leaf T + 2 image:
#                 sha256("VGEN-v2|leaf" || u32 leaf || descriptor_hash || content_digest
#                        || u64 byte_length || u32 n_blobs || versioned hashes)
# The blob encoding itself is in vgen/blob.py. Everything above this block is unchanged (v1).
# ---------------------------------------------------------------------------------------------
LEAF_V2_TAG = b"VGEN-v2|leaf"
PROFILE_TAG = b"VGEN-v2|profile"
BLOB_ENCODING_V2 = "simple31-v1"
RESIDUAL_SCALE = 10**9  # on-chain residual = round(value * 1e9), uint64
UINT64_MAX = 2**64 - 1


def descriptor_v2(kind: str, dtype: str, shape, encoding: str = BLOB_ENCODING_V2) -> bytes:
    return f"VGEN-v2|desc|{kind}|{dtype}|{','.join(map(str, shape))}|{encoding}".encode()


def descriptor_hash(kind: str, dtype: str, shape, encoding: str = BLOB_ENCODING_V2) -> bytes:
    return sha256(descriptor_v2(kind, dtype, shape, encoding))


def leaf_v2(index: int, desc_hash: bytes, content_digest: bytes, byte_length: int,
            versioned_hashes: list[bytes]) -> bytes:
    if len(desc_hash) != 32 or len(content_digest) != 32 or any(len(v) != 32 for v in versioned_hashes):
        raise ValueError("hashes must be 32 bytes")
    if not versioned_hashes:
        raise ValueError("an object has at least one blob")
    return sha256(LEAF_V2_TAG + index.to_bytes(4, "big") + desc_hash + content_digest
                  + byte_length.to_bytes(8, "big") + len(versioned_hashes).to_bytes(4, "big")
                  + b"".join(versioned_hashes))


def profile_id(meta_hash: bytes, tau_pass: list[int], tau_fail: list[int]) -> bytes:
    """Content address of a tolerance profile; entries: 0 = x_T check, 1..T = steps, T + 1 = image."""
    if len(meta_hash) != 32 or len(tau_pass) != len(tau_fail):
        raise ValueError("bad profile")
    return sha256(PROFILE_TAG + meta_hash + len(tau_pass).to_bytes(4, "big")
                  + b"".join(int(t).to_bytes(32, "big") for t in tau_pass)
                  + b"".join(int(t).to_bytes(32, "big") for t in tau_fail))


def required_leaves(steps: list[int], num_steps: int) -> list[int]:
    """Leaves a complete response must deliver: states s-1 and s of every challenged step s, x_T
    (leaf 1), the final latent (leaf T + 1) and the image (leaf T + 2)."""
    req = {1, num_steps + 1, num_steps + 2}
    for s in steps:
        req |= {s, s + 1}
    return sorted(req)


def check_indices(steps: list[int], num_steps: int) -> list[int]:
    """Checks a verifier may report on, in the arbiter's canonical (ascending) order."""
    return sorted({0, num_steps + 1} | set(steps))


def scale_residual(x: float) -> int:
    if x != x or x == float("inf"):
        return UINT64_MAX
    return min(int(round(max(x, 0.0) * RESIDUAL_SCALE)), UINT64_MAX)


def classify(residual: int, tau_pass: int, tau_fail: int) -> str:
    """Three-state rule of DiffSettle.report: <= tau_pass pass, >= tau_fail fail, otherwise grey."""
    if residual <= tau_pass:
        return "pass"
    return "fail" if residual >= tau_fail else "grey"


def check_for_leaf(leaf: int, steps: list[int], num_steps: int) -> int:
    """The check a malformed or undecodable object is reported on (residual UINT64_MAX): x_T -> 0,
    final latent and image -> T + 1, an intermediate state -> the lowest challenged step that uses it."""
    if leaf == 1:
        return 0
    if leaf in (num_steps + 1, num_steps + 2):
        return num_steps + 1
    i = leaf - 1  # state i is the output of step i and the input of step i + 1
    users = [s for s in (i, i + 1) if s in steps]
    if not users:
        raise ValueError(f"leaf {leaf} is not used by any challenged check")
    return min(users)

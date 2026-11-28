"""Known-answer tests for the protocol primitives (independent re-derivations, no torch)."""
import hashlib
import math
import struct

import numpy as np
import pytest

from vgen.spec import (MerkleTree, ZERO32, challenge_steps, derive_gaussian, image_digest, inner_node,
                       job_digest, latent_digest, leaf_node, tensor_digest, verify_proof)

H = lambda b: hashlib.sha256(b).digest()


def test_tensor_digest_known_answer():
    a = np.array([[1.0, -2.0]], dtype=np.float32)
    expect = H(b"VGEN-v1|latent|float32|1,2|" + struct.pack("<2f", 1.0, -2.0))
    assert latent_digest(a) == expect
    # dtype, shape and kind are all bound
    assert tensor_digest(a.reshape(2, 1), "latent") != expect
    assert tensor_digest(a, "image") != expect
    with pytest.raises(ValueError):
        latent_digest(a.astype(np.float64))
    img = np.zeros((2, 2, 3), np.uint8)
    assert image_digest(img) == H(b"VGEN-v1|image|uint8|2,2,3|" + bytes(12))


def test_job_digest_canonical_json():
    a = job_digest({"b": 1, "a": "x"})
    assert a == job_digest({"a": "x", "b": 1})
    assert a == H(b'VGEN-v1|job|{"a":"x","b":1}')


def test_merkle_known_root_n3():
    d = [H(bytes([i])) for i in range(3)]
    l = [H(b"\x00" + x) for x in d]
    expect = H(b"\x01" + H(b"\x01" + l[0] + l[1]) + H(b"\x01" + l[2] + ZERO32))
    t = MerkleTree(d)
    assert t.root == expect
    assert t.proof(2) == [ZERO32, H(b"\x01" + l[0] + l[1])]


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 8, 9, 23, 33, 53])
def test_merkle_all_proofs_verify_and_tamper_fails(n):
    d = [H(b"leaf" + i.to_bytes(4, "big")) for i in range(n)]
    t = MerkleTree(d)
    for i in range(n):
        p = t.proof(i)
        assert verify_proof(t.root, d[i], i, n, p)
        assert not verify_proof(t.root, H(b"other"), i, n, p)
        if n > 1:
            assert not verify_proof(t.root, d[i], (i + 1) % n, n, p)
            bad = list(p)
            bad[0] = H(bad[0])
            assert not verify_proof(t.root, d[i], i, n, bad)
    assert not verify_proof(t.root, d[0], n, n, t.proof(0))  # out-of-range index (padding slot)
    assert not verify_proof(t.root, d[0], 0, n, t.proof(0) + [ZERO32])  # wrong proof length


def test_inner_node_cannot_pose_as_leaf():
    d = [H(bytes([i])) for i in range(4)]
    t = MerkleTree(d)
    left = inner_node(leaf_node(d[0]), leaf_node(d[1]))
    # a node value is not accepted as a leaf digest (domain separation)
    assert not verify_proof(t.root, left, 0, 2, [t.levels[1][1]])


def _reference_gaussian(seed, tag, index, shape):
    """Independent scalar re-implementation of the noise spec."""
    n = int(np.prod(shape))
    m = n + (n & 1)
    key = f"VGEN-v1|noise|{seed}|{tag}|{index}|{','.join(map(str, shape))}".encode()
    raw = hashlib.shake_256(key).digest(4 * m)
    u = [(v + 0.5) / 2**32 for v in struct.unpack(f"<{m}I", raw)]
    out = []
    for j in range(0, m, 2):
        r = math.sqrt(-2.0 * math.log(u[j]))
        out += [r * math.cos(2 * math.pi * u[j + 1]), r * math.sin(2 * math.pi * u[j + 1])]
    return np.array(out[:n], dtype=np.float64).reshape(shape)


def test_noise_matches_reference_and_is_deterministic():
    for shape in [(1, 4, 3, 3), (2, 5)]:  # odd and even element counts
        z = derive_gaussian(7, "step", 3, shape)
        assert z.dtype == np.float32 and z.shape == shape
        np.testing.assert_array_equal(z, _reference_gaussian(7, "step", 3, shape).astype(np.float32))
        np.testing.assert_array_equal(z, derive_gaussian(7, "step", 3, shape))
    a = derive_gaussian(7, "step", 3, (64,))
    assert not np.array_equal(a, derive_gaussian(7, "step", 4, (64,)))
    assert not np.array_equal(a, derive_gaussian(8, "step", 3, (64,)))
    assert not np.array_equal(a, derive_gaussian(7, "init", 3, (64,)))


def test_noise_statistics():
    z = derive_gaussian(123, "init", 0, (1_000_000,)).astype(np.float64)
    assert abs(z.mean()) < 0.005
    assert abs(z.std() - 1.0) < 0.005
    assert abs(np.mean(z**4) - 3.0) < 0.05  # Gaussian kurtosis
    assert abs(np.mean(np.abs(z) < 1.0) - 0.6827) < 0.003


def test_challenge_steps():
    root = H(b"root")
    for k in [1, 3, 8]:
        s = challenge_steps(H(b"r1"), root, 20, k)
        assert len(s) == k and len(set(s)) == k and all(1 <= x <= 20 for x in s)
        assert s == challenge_steps(H(b"r1"), root, 20, k)
    assert sorted(challenge_steps(H(b"r"), root, 5, 99)) == [1, 2, 3, 4, 5]
    # first index is an independent re-derivation
    h = H(H(b"r1") + root + (0).to_bytes(4, "big"))
    assert challenge_steps(H(b"r1"), root, 20, 1) == [1 + int.from_bytes(h, "big") % 20]
    # roughly uniform over many randomness values
    counts = np.zeros(10)
    for i in range(5000):
        counts[challenge_steps(H(i.to_bytes(4, "big")), root, 10, 1)[0] - 1] += 1
    chi2 = float(((counts - 500) ** 2 / 500).sum())
    assert chi2 < 27.9  # p ~ 0.001 for 9 dof

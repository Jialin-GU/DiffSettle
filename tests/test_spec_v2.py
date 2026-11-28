"""Leaf v2 / commitment v2 (vgen/spec.py, vgen/trace.py) and the golden vectors shared with
contracts/test/GoldenV2.sol."""
import hashlib
import os
import re
import struct

import numpy as np
import pytest

from vgen import blob as B
from vgen.engine import ComputeSettings, GuidedDenoiser, configure_unet, generate, make_schedule
from vgen.models import decode, tiny_cond, tiny_unet, tiny_vae
from vgen.spec import (MerkleTree, challenge_steps, check_indices, classify, descriptor_hash, descriptor_v2,
                       leaf_v2, num_leaves, profile_id, required_leaves, scale_residual, sha256)
from vgen.trace import check_opening_v2, commit, commit_v2, decode_evidence, open_v2

H = lambda b: hashlib.sha256(b).digest()  # noqa: E731
GOLDEN_V2 = os.path.join(os.path.dirname(__file__), "..", "contracts", "test", "GoldenV2.sol")


def fake_sidecar(arr, kind, leaf):
    """Fast stand-in for KZG in logic tests: 'versioned hash' = 0x01 || sha256('fake' || blob)[1:]."""
    blobs = B.encode_object(arr, kind, leaf)
    vh = [b"\x01" + H(b"fake" + b)[1:] for b in blobs]
    return B.Sidecar(blobs, [b"\x00" * 48] * len(blobs), [b"\x00" * 48] * len(blobs), vh, backend="fake")


def test_leaf_v2_known_answer():
    d, c, v = H(b"d"), H(b"c"), [H(b"v1"), H(b"v2")]
    expect = H(b"VGEN-v2|leaf" + struct.pack(">I", 7) + d + c + struct.pack(">Q", 65604)
               + struct.pack(">I", 2) + v[0] + v[1])
    assert leaf_v2(7, d, c, 65604, v) == expect
    assert leaf_v2(8, d, c, 65604, v) != expect  # index bound (A12)
    assert leaf_v2(7, d, c, 65604, v[::-1]) != expect  # blob order bound
    assert leaf_v2(7, d, c, 65605, v) != expect
    with pytest.raises(ValueError):
        leaf_v2(7, d, c, 1, [])


def test_descriptor_is_canonical():
    assert descriptor_v2("latent", "float32", (1, 4, 64, 64)) == b"VGEN-v2|desc|latent|float32|1,4,64,64|simple31-v1"
    assert descriptor_hash("latent", "float32", (1, 4, 64, 64)) != descriptor_hash("latent", "float16", (1, 4, 64, 64))


def test_profile_id_known_answer():
    meta = H(b"m")
    expect = H(b"VGEN-v2|profile" + meta + struct.pack(">I", 3) + b"".join(x.to_bytes(32, "big") for x in
                                                                          [0, 10, 20, 0, 30, 40]))
    assert profile_id(meta, [0, 10, 20], [0, 30, 40]) == expect


def test_required_leaves_and_checks():
    assert required_leaves([3, 7], 8) == [1, 3, 4, 7, 8, 9, 10]
    assert required_leaves([1, 8], 8) == [1, 2, 8, 9, 10]  # x_T and the final latent shared with steps
    assert check_indices([7, 3], 8) == [0, 3, 7, 9]


def test_residual_scaling_and_three_state_rule():
    assert scale_residual(1.5e-5) == 15000
    assert scale_residual(float("nan")) == scale_residual(float("inf")) == 2**64 - 1
    assert scale_residual(-1.0) == 0 and scale_residual(1e30) == 2**64 - 1
    assert classify(1000, 1000, 5000) == "pass"
    assert classify(1001, 1000, 5000) == "grey"
    assert classify(5000, 1000, 5000) == "fail"
    assert classify(0, 0, 0) == "pass" and classify(1, 0, 0) == "fail"  # no grey zone for x_T


def _sol_array(src: str, name: str) -> list[int]:
    body = re.search(rf"function {name}\(\)[^{{]*{{(.*?)\n    }}", src, re.S).group(1)
    return [int(x, 0) for x in re.findall(r"\] = (0x[0-9a-f]+|\d+);", body)]


def _sol_const(src: str, name: str) -> int:
    return int(re.search(rf"{name} = (0x[0-9a-f]+|\d+);", src).group(1), 0)


def test_golden_v2_file_matches_python():
    """Re-derive every vector in contracts/test/GoldenV2.sol (written by tools/make_golden.py)."""
    src = open(GOLDEN_V2, encoding="utf-8").read()
    b32 = lambda x: x.to_bytes(32, "big")  # noqa: E731
    leaves = [b32(x) for x in _sol_array(src, "leaves")]
    desc, cont, allvh = (_sol_array(src, n) for n in ("descriptorHashes", "contentDigests", "allVhashes"))
    lens, counts = _sol_array(src, "byteLengths"), _sol_array(src, "vhashCounts")
    T = _sol_const(src, "uint32 internal constant T")
    assert len(leaves) == num_leaves(T) and counts[-1] == 2  # the image is a 2-blob object
    off = 0
    for i in range(T + 2):
        vh = [b32(x) for x in allvh[off:off + counts[i]]]
        off += counts[i]
        assert leaf_v2(i + 1, b32(desc[i]), b32(cont[i]), lens[i], vh) == leaves[i + 1]
    assert desc[0] == _sol_const(src, "STATE_DESC") and desc[-1] == _sol_const(src, "IMAGE_DESC")
    root = MerkleTree(leaves).root
    assert root == b32(_sol_const(src, "ROOT"))
    rand = b32(_sol_const(src, "RAND"))
    assert challenge_steps(rand, root, T, _sol_const(src, "uint8 internal constant K")) == _sol_array(src, "steps")
    assert profile_id(b32(_sol_const(src, "PROFILE_META")), _sol_array(src, "tauPass"),
                      _sol_array(src, "tauFail")) == b32(_sol_const(src, "PROFILE_ID"))
    # the job digest and the leaf descriptors are the ones commit_v2 produces for the golden job
    assert desc[0] == int.from_bytes(descriptor_hash("latent", "float32", (1, 4, 2, 2)), "big")
    assert desc[-1] == int.from_bytes(descriptor_hash("image", "uint8", (256, 200, 3)), "big")


SHAPE = (1, 4, 8, 8)


def _job(T):
    return {"protocol": "vgen-v2", "model": "tiny-unet-seed0", "prompt": "a red cube", "negative": "",
            "seed": 42, "sampler": "euler_a", "eta": 1.0, "num_steps": T, "guidance": 5.0, "shape": list(SHAPE)}


def _run(T=4):
    cs = ComputeSettings(threads=1)
    den = GuidedDenoiser(configure_unet(tiny_unet(0), cs), tiny_cond("a red cube"), tiny_cond(""), 5.0, cs)
    states = generate(den, make_schedule("euler_a", T, eta=1.0), 42, SHAPE)
    return states, decode(tiny_vae(), states[-1], 0.18215)


def test_commit_v2_open_decode_roundtrip():
    states, image = _run()
    c = commit_v2(_job(4), states, image, sidecar_fn=fake_sidecar)
    assert len(c.leaves) == num_leaves(4) and c.leaves[0] == commit(_job(4), states, image).leaves[0]
    assert c.image_digest == commit(_job(4), states, image).leaves[-1]  # v1 image digest is the attestation key
    steps = challenge_steps(sha256(b"post-commit randomness"), c.root, 4, 2)
    for leaf in required_leaves(steps, 4):
        o = open_v2(c, leaf)
        assert check_opening_v2(c.root, 4, o)
        blobs = c.objects[leaf].sidecar.blobs
        got = decode_evidence(o, blobs)
        want = image if leaf == 6 else states[leaf - 1]
        assert np.array_equal(got, want)
        # a blob of another state is rejected by the verifier even if the chain accepted its hash
        other = c.objects[2 if leaf != 2 else 3].sidecar.blobs
        with pytest.raises(ValueError):
            decode_evidence(o, other)
        assert not check_opening_v2(c.root, 4, {**o, "leaf": leaf % 5 + 1})  # moved to another position
        assert not check_opening_v2(c.root, 4, {**o, "vhashes": [H(b"x")]})


def test_commit_v2_binds_every_state():
    states, image = _run()
    root = commit_v2(_job(4), states, image, sidecar_fn=fake_sidecar).root
    for i in range(len(states)):
        bad = [s.copy() for s in states]
        bad[i].flat[0] = np.nextafter(bad[i].flat[0], np.float32(np.inf))
        assert commit_v2(_job(4), bad, image, sidecar_fn=fake_sidecar).root != root


@pytest.mark.skipif(not os.path.exists(B.foundry_bin("cast")), reason="Foundry cast not installed")
def test_commit_v2_with_real_kzg():
    states, image = _run(T=2)
    c = commit_v2(_job(2), states, image, workers=2)
    assert all(o.sidecar.backend in ("foundry-cast", "ckzg") for o in c.objects.values())
    for leaf, o in c.objects.items():
        assert o.n_blobs == 1 and o.vhashes[0][:1] == b"\x01"
        assert check_opening_v2(c.root, 2, open_v2(c, leaf))
    assert commit_v2(_job(2), states, image).root == c.root  # deterministic commitments


def test_job_layout_matches_model_sizes():
    from vgen.trace import job_layout

    lay = job_layout({"shape": [1, 4, 64, 64], "num_steps": 30})
    assert lay["image_shape"] == (512, 512, 3) and (lay["state_blobs"], lay["image_blobs"]) == (1, 7)
    assert lay["state_desc"] == descriptor_hash("latent", "float32", (1, 4, 64, 64))
    lay = job_layout({"shape": [1, 4, 128, 128], "num_steps": 30})
    assert (lay["state_blobs"], lay["image_blobs"]) == (3, 25)


def test_check_for_malformed_object():
    from vgen.spec import check_for_leaf

    # T = 8, steps 3 and 7: x_T -> 0, final latent and image -> T + 1, a state -> lowest step using it
    assert [check_for_leaf(leaf, [3, 7], 8) for leaf in (1, 3, 4, 7, 8, 9, 10)] == [0, 3, 3, 7, 7, 9, 9]
    with pytest.raises(ValueError):
        check_for_leaf(5, [3, 7], 8)  # state 4 is not used by a challenged step


def test_low_resolution_trajectory_is_rejected_by_the_verifier():
    """H1: job descriptor says 1x4x8x8, the prover generates a cheaper, internally consistent
    1x4x4x4 trajectory. Without the job the evidence decodes fine; bound to the job it is rejected."""
    from vgen.trace import job_layout

    job = {**_job(4), "image_shape": [16, 16, 3]}  # shape (1, 4, 8, 8); the tiny VAE upsamples by 2
    cs = ComputeSettings(threads=1)
    den = GuidedDenoiser(configure_unet(tiny_unet(0), cs), tiny_cond("a red cube"), tiny_cond(""), 5.0, cs)
    low = generate(den, make_schedule("euler_a", 4, eta=1.0), 42, (1, 4, 4, 4))
    image = decode(tiny_vae(), low[-1], 0.18215)
    c = commit_v2(job, low, image, sidecar_fn=fake_sidecar)
    for leaf in (1, 3, 6):
        o = open_v2(c, leaf)
        assert check_opening_v2(c.root, 4, o)  # internally consistent
        decode_evidence(o, c.objects[leaf].sidecar.blobs)  # and decodable without the job
        with pytest.raises(ValueError, match="layout"):
            decode_evidence(o, c.objects[leaf].sidecar.blobs, job)
    assert c.objects[1].descriptor_hash != job_layout(job)["state_desc"]
    # the honest trajectory passes the same job-bound check
    states, img = _run()
    h = commit_v2(job, states, img, sidecar_fn=fake_sidecar)
    for leaf in (1, 3, 6):
        decode_evidence(open_v2(h, leaf), h.objects[leaf].sidecar.blobs, job)

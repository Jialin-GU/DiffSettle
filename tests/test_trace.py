"""Commitment, openings and storage round trip."""
import numpy as np

from vgen.engine import ComputeSettings, GuidedDenoiser, check_step, configure_unet, generate, make_schedule
from vgen.models import decode, tiny_cond, tiny_unet, tiny_vae
from vgen.spec import challenge_steps, num_leaves, sha256, verify_proof
from vgen.trace import (check_job_leaf, check_opening, commit, load_trace, open_image, open_state,
                        save_trace)

SHAPE = (1, 4, 8, 8)


def _job(T):
    return {"protocol": "vgen-v1", "model": "tiny-unet-seed0", "prompt": "a red cube", "negative": "",
            "seed": 42, "sampler": "ddim", "eta": 0.0, "num_steps": T, "guidance": 5.0, "shape": list(SHAPE)}


def _run(T=6):
    cs = ComputeSettings(threads=1)
    den = GuidedDenoiser(configure_unet(tiny_unet(0), cs), tiny_cond("a red cube"), tiny_cond(""), 5.0, cs)
    sched = make_schedule("ddim", T)
    states = generate(den, sched, 42, SHAPE)
    image = decode(tiny_vae(), states[-1], 0.18215)
    return den, sched, states, image


def test_commit_open_verify_roundtrip(tmp_path):
    den, sched, states, image = _run()
    c = commit(_job(6), states, image)
    assert len(c.leaves) == num_leaves(6) == 9
    assert check_job_leaf(c.root, _job(6), c.tree.proof(0))
    assert not check_job_leaf(c.root, {**_job(6), "seed": 43}, c.tree.proof(0))

    for s in challenge_steps(sha256(b"post-commit randomness"), c.root, 6, 3):
        o_in, o_out = open_state(c, states, s - 1), open_state(c, states, s)
        assert check_opening(c.root, 6, o_in, "latent") and check_opening(c.root, 6, o_out, "latent")
        assert check_step(den, sched, 42, s, o_in["data"], o_out["data"])["max_abs_x"] == 0.0
        forged = {**o_out, "data": o_out["data"] + np.float32(1e-6)}
        assert not check_opening(c.root, 6, forged, "latent")
        swapped = {**o_out, "index": o_in["index"]}
        assert not check_opening(c.root, 6, swapped, "latent")
    assert check_opening(c.root, 6, open_image(c, image), "image")

    save_trace(str(tmp_path / "job"), c, states, image)
    manifest, states2, image2 = load_trace(str(tmp_path / "job"))
    c2 = commit(manifest["job"], states2, image2)
    assert c2.root == c.root and c2.root.hex() == manifest["root"]
    assert np.array_equal(image2, image)


def test_root_binds_every_state():
    _, _, states, image = _run()
    root = commit(_job(6), states, image).root
    for i in range(len(states)):
        bad = list(states)
        bad[i] = bad[i].copy()
        bad[i].flat[0] = np.nextafter(bad[i].flat[0], np.float32(np.inf))  # one ulp
        assert commit(_job(6), bad, image).root != root

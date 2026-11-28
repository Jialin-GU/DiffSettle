"""Fast unit tests of the W2 runners (exp/common.py, cert_run, matrix_run, steer_run, smoke_run, queue helpers).
Tiny random models only; CPU only; no downloads."""
import hashlib
import json
import os
import stat

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from exp import cert_run, common as C, gate_run as G, matrix_run, smoke_run, steer_run  # noqa: E402
from vgen import engine as E  # noqa: E402
from vgen import models as Mo  # noqa: E402
from vgen.spec import latent_digest  # noqa: E402
from vgen.trace import commit  # noqa: E402

T_TINY = 4


@pytest.fixture(autouse=True)
def _fast_env(monkeypatch):
    """Environment capture runs `pip freeze` (seconds); not needed for these tests."""
    monkeypatch.setattr(C, "capture_env", lambda device, extra=None: {"device": device, **(extra or {})})


@pytest.fixture()
def root(tmp_path):
    tsv = tmp_path / "parti.tsv"
    C.make_dry_tsv(str(tsv))
    C.write_ranked(str(tmp_path / "results"), str(tsv))
    return str(tmp_path / "results")


# ----------------------------------------------------------------------------------------------
# Prompt ranks (PREREG 0) agree with the gate's hashing
# ----------------------------------------------------------------------------------------------
def test_prompt_ranks_agree_with_gate(tmp_path):
    tsv = str(tmp_path / "p.tsv")
    C.make_dry_tsv(tsv)  # 520 unique prompts + 3 duplicates + 1 empty prompt
    ranked = C.rank_prompts(tsv)
    gate = G.select_prompts(tsv)
    assert ranked["n_unique"] == 520 == gate["n_unique"]
    assert ranked["prompts"][:50] == gate["prompts"] and ranked["prompts"][50:100] == gate["swap_prompts"]
    keys = [hashlib.sha256(p.encode()).digest() for p in ranked["prompts"]]
    assert keys == sorted(keys) and len(set(ranked["prompts"])) == 520
    sel = {k: C.select_ranks(ranked, k) for k in C.RANGES}
    assert [len(sel[k]) for k in ("e3_calib", "e3_test", "e2_sd15", "e2_sdxl", "e4")] == [40, 300, 20, 10, 30]
    assert [r for r, _ in sel["e3_calib"]] == list(range(101, 141))
    assert sel["e3_test"][0] == (141, ranked["prompts"][140]) and sel["e3_test"][-1][0] == 440
    assert sel["e2_sdxl"] == sel["e2_sd15"][:10]
    disjoint = ["gate", "gate_swap", "e3_calib", "e3_test", "e2_sd15", "e4"]
    ranks = [r for k in disjoint for r, _ in sel[k]]
    assert len(ranks) == len(set(ranks)) == 490  # the experiments do not overlap
    assert C.select_ranks(ranked, "e3_test", limit=3) == sel["e3_test"][:3]
    assert all(C.job_seed(p) == G.gate_seed(p) for _, p in sel["e3_calib"])
    # cross-check with the gate's prompts.json, and refuse a mismatching one
    gp = tmp_path / "prompts.json"
    gp.write_text(json.dumps(gate), encoding="utf-8")
    assert "agree" in C.check_gate_prompts(ranked, str(gp))
    gp.write_text(json.dumps({**gate, "prompts": gate["prompts"][::-1]}), encoding="utf-8")
    with pytest.raises(C.RefusedError):
        C.check_gate_prompts(ranked, str(gp))


def test_ranked_file_is_written_once(tmp_path):
    a, b = str(tmp_path / "a.tsv"), str(tmp_path / "b.tsv")
    C.make_dry_tsv(a)
    C.make_dry_tsv(b, n=510)
    r = str(tmp_path / "res")
    assert C.write_ranked(r, a)[1] is True
    assert C.write_ranked(r, a)[1] is False  # idempotent
    with pytest.raises(C.RefusedError):
        C.write_ranked(r, b)  # a different TSV never overwrites the ranked list


def test_e4_pairs_follow_prereg(root):
    ranked = C.load_ranked(root)
    pairs = C.e4_pairs(ranked)
    assert len(pairs) == 30
    for p in pairs:
        assert p["src_rank"] == 461 + p["i"] and p["tgt_rank"] == 461 + (p["i"] + 15) % 30
        assert p["tgt"] == ranked["prompts"][p["tgt_rank"] - 1]
    assert C.e4_direction_seed(pairs[0]["src"]) != C.e4_direction_seed(pairs[1]["src"])
    assert C.e4_direction_seed(pairs[0]["src"]) == C.e4_direction_seed(pairs[0]["src"])


def test_compute_configs():
    assert C.R_STAR == G.REF and C.rstar_config("B").settings == G.BENIGN_B["B9"]
    assert sorted(C.CONFIGS) == ["A-bf16", "A-fp16", "A-fp32", "B-bf16", "B-fp16", "B-fp32"]
    assert C.CONFIGS["A-fp32"].settings == G.BENIGN_A["B5"] == dataclasses_replace(G.REF, dtype="float32")
    assert C.CONFIGS["B-fp32"].settings == G.BENIGN_B["B10"] and not C.CONFIGS["B-fp32"].settings.tf32
    assert C.CONFIGS["A-bf16"].settings == G.BENIGN_A["B4"]
    rt = C.runtime_settings(G.BENIGN_A["B3"], "dry")
    assert (rt.device, rt.dtype, rt.attn, rt.threads, rt.tf32) == ("cpu", "float32", "sdpa_math", 4, False)
    assert C.runtime_settings(G.REF, "tiny", real_dtype=True).dtype == "float16"
    assert C.runtime_settings(G.REF, "real") is G.REF


def dataclasses_replace(cs, **kw):
    import dataclasses

    return dataclasses.replace(cs, **kw)


# ----------------------------------------------------------------------------------------------
# Trajectory storage with SHA-256 manifests
# ----------------------------------------------------------------------------------------------
def _toy_traj(T=3):
    rng = np.random.default_rng(0)
    states = [rng.standard_normal((1, 4, 8, 8)).astype(np.float32) for _ in range(T + 1)]
    img = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    job = {"protocol": "vgen-v1", "model": "toy", "prompt": "p", "negative": "", "seed": 1, "sampler": "euler_a",
           "eta": 1.0, "num_steps": T, "guidance": 7.5, "shape": [1, 4, 8, 8]}
    return states, img, job


def test_manifest_hashes_and_tamper_detection(tmp_path):
    states, img, job = _toy_traj()
    d = str(tmp_path / "traj")
    assert not C.trajectory_done(d)
    man = C.save_trajectory(d, states, img, {"experiment": "test"}, job)
    assert C.trajectory_done(d)
    for f in (C.STATES_FILE, C.IMAGE_FILE):
        with open(os.path.join(d, f), "rb") as fh:
            data = fh.read()
        assert man["files"][f] == {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    assert man["state_digests"] == [latent_digest(s).hex() for s in states]
    assert man["merkle_root"] == commit(job, states, img).root.hex()
    m2, s2, i2 = C.load_trajectory(d)
    assert m2 == C.read_json(os.path.join(d, C.MANIFEST_FILE)) and np.array_equal(i2, img)
    assert all(np.array_equal(a, b) for a, b in zip(s2, states))
    with open(os.path.join(d, C.STATES_FILE), "r+b") as fh:  # flip one byte of the last state
        fh.seek(-1, 2)
        last = fh.read(1)
        fh.seek(-1, 2)
        fh.write(bytes([last[0] ^ 1]))
    with pytest.raises(C.ManifestError):
        C.load_trajectory(d)
    C.load_trajectory(d, verify=False)  # explicit opt-out still loads


def test_strict_json_and_atomic_write(tmp_path):
    p = str(tmp_path / "u.json")
    C.write_json(p, {"a": float("nan"), "b": [np.float32(1.5), float("inf")], "c": np.int64(3), "d": np.bool_(True)})
    with open(p, encoding="utf-8") as f:
        raw = f.read()
    assert "NaN" not in raw and "Infinity" not in raw
    assert json.loads(raw) == {"a": None, "b": [1.5, None], "c": 3, "d": True}
    assert os.listdir(tmp_path) == ["u.json"]  # no temporary file left behind
    rows = [{"step": 1, "rel_eps": 0.1}, {"step": 2, "rel_eps": None}, {"step": 3, "rel_eps": 0.5}]
    assert C.exceed_steps(rows, [0.2, 0.2, None]) == [2]  # non-finite error exceeds; null tau = no limit
    assert C.rows_summary(rows)["max_rel_eps"] is None and C.rows_summary(rows)["n_nonfinite"] == 1


# ----------------------------------------------------------------------------------------------
# E3: tau freezing, refusal, resume
# ----------------------------------------------------------------------------------------------
def _fake_calibration(cert, values):
    """Cross units for both directions with prescribed rel_eps per (rank, direction, step)."""
    for k, (r, p) in enumerate(cert.jobs("calib")):
        for j, (v, prod) in enumerate((("B", "A"), ("A", "B"))):
            rows = [{"step": s, "t": 0, "rel_eps": values[k][j][s - 1], "rel_x": 0.0, "max_abs_x": 0.0, "finite": True}
                    for s in range(1, T_TINY + 1)]
            C.write_json(cert.unit_path("calib", v, prod, r),
                         {"status": "ok", "steps": rows, "vae_cross": {"local_max": 0.5 + k + j}})


def test_tau_freeze_values_hash_and_refusal(root):
    cert = cert_run.Cert(root, "A", "tiny", limit=2)
    with pytest.raises(C.RefusedError):  # nothing to freeze yet
        cert.freeze_tau()
    vals = [[[0.01, 0.02, 0.03, 0.04], [0.02, 0.01, 0.05, 0.01]], [[0.03, 0.00, 0.01, 0.02], [0.01, 0.04, 0.02, 0.03]]]
    _fake_calibration(cert, vals)
    with pytest.raises(C.RefusedError):  # test phases refuse before freezing
        cert.produce("test")
    table, sha, created = cert.freeze_tau()
    assert created
    assert table["M_s"] == [0.03, 0.04, 0.05, 0.04]
    assert table["tau"] == pytest.approx([0.09, 0.12, 0.15, 0.12]) and table["tau_c2"] == pytest.approx([0.06, 0.08, 0.10, 0.08])
    assert table["tau_img"] == pytest.approx(3 * 2.5) and table["valid_for_e4"]
    table_p, sha_p, lock_p = cert_run.tau_paths(root)
    with open(table_p, "rb") as f:
        data = f.read()
    assert hashlib.sha256(data).hexdigest() == sha == open(sha_p, encoding="utf-8").read().split()[0]
    assert not os.stat(table_p).st_mode & stat.S_IWUSR and os.path.exists(lock_p)
    # refuse to overwrite: a second freeze keeps the table byte for byte, even if the inputs changed
    _fake_calibration(cert, [[[1.0] * 4] * 2] * 2)
    t2, sha2, created2 = cert.freeze_tau()
    assert not created2 and sha2 == sha and open(table_p, "rb").read() == data
    assert cert_run.load_frozen_tau(root)[1] == sha
    # a modified table is detected
    os.chmod(table_p, stat.S_IWUSR | stat.S_IRUSR)
    with open(table_p, "ab") as f:
        f.write(b" ")
    with pytest.raises(C.RefusedError):
        cert_run.load_frozen_tau(root)


def test_tau_freeze_refuses_incomplete_calibration(root):
    cert = cert_run.Cert(root, "A", "tiny", limit=2)
    _fake_calibration(cert, [[[0.01] * 4] * 2] * 2)
    os.remove(cert.unit_path("calib", "A", "B", cert.jobs("calib")[1][0]))
    with pytest.raises(C.RefusedError, match="incomplete"):
        cert.freeze_tau()
    table, _, created = cert.freeze_tau(allow_incomplete=True)
    assert created and table["calibration"]["missing"] and table["calibration"]["n_cross_units"] == 3


def test_e3_end_to_end_tiny_with_resume(root, monkeypatch):
    certs = {m: cert_run.Cert(root, m, "tiny", limit=2) for m in "AB"}
    for c in certs.values():
        c.produce("calib")
    calls = []
    real_generate = E.generate
    monkeypatch.setattr(E, "generate", lambda *a, **k: calls.append(1) or real_generate(*a, **k))
    certs["A"].produce("calib")  # resume: everything is already there
    assert calls == []
    # a half-written trajectory (no manifest) is regenerated; complete ones are left alone
    r0, r1 = (r for r, _ in certs["A"].jobs("calib"))
    os.remove(os.path.join(certs["A"].traj_dir("calib", "A", r1), C.MANIFEST_FILE))
    keep = os.path.getmtime(os.path.join(certs["A"].traj_dir("calib", "A", r0), C.MANIFEST_FILE))
    certs["A"].produce("calib")
    assert len(calls) == 1
    assert os.path.getmtime(os.path.join(certs["A"].traj_dir("calib", "A", r0), C.MANIFEST_FILE)) == keep
    for c in certs.values():
        c.verify("calib")
    u = C.read_json(certs["B"].unit_path("calib", "B", "A", r0))
    assert u["kind"] == "cross" and u["status"] == "ok" and len(u["steps"]) == T_TINY and u["vae_cross"]["identical"]
    assert C.read_json(certs["A"].unit_path("calib", "A", "A", r0))["kind"] == "same"
    n_units = len(os.listdir(os.path.join(certs["A"].dir, "verify", "calib", "A_verifies_B")))
    certs["A"].verify("calib")  # resume: no new units
    assert len(os.listdir(os.path.join(certs["A"].dir, "verify", "calib", "A_verifies_B"))) == n_units
    table, sha, _ = certs["A"].freeze_tau()
    for c in certs.values():
        c.produce("test")
    for c in certs.values():
        c.verify("test")
    tu = C.read_json(certs["A"].unit_path("test", "A", "B", certs["A"].jobs("test")[0][0]))
    assert tu["tau_table_sha256"] == sha and isinstance(tu["exceed_steps"], list)
    rep = certs["A"].report()
    assert rep["n_jobs_complete"] == 2 and rep["tau_table_sha256"] == sha


# ----------------------------------------------------------------------------------------------
# E4: steering budget
# ----------------------------------------------------------------------------------------------
def _tiny_dens():
    cs = E.ComputeSettings(threads=1)
    unet = E.configure_unet(Mo.tiny_unet(0), cs)
    mk = lambda p: E.GuidedDenoiser(unet, Mo.tiny_cond(p), Mo.tiny_cond(""), 7.5, cs)  # noqa: E731
    return mk("a red cube"), mk("a blue sphere on grass")


@pytest.mark.parametrize("mode", ["steer", "rand"])
def test_steered_step_rel_eps_equals_budget(mode):
    dh, dt = _tiny_dens()
    sched = E.make_schedule("euler_a", 6, eta=1.0)
    tau = [0.02, 0.05, 0.03, 0.04, 0.02, 0.06]
    shape = (1, 4, 8, 8)
    for b in steer_run.BUDGETS:
        rows = []
        fn = steer_run.steering_eps_fn(dh, dt, sched, tau, b, mode, 1234, shape, rows)
        states = E.generate(dh, sched, 7, shape, eps_fn=fn)
        for s in range(1, 7):
            assert not rows[s - 1]["capped"]
            assert rows[s - 1]["ratio"] == pytest.approx(b * tau[s - 1], rel=1e-9)
            got = E.check_step(dh, sched, 7, s, states[s - 1], states[s])["rel_eps"]  # same model, same settings
            assert got == pytest.approx(b * tau[s - 1], rel=1e-3), (mode, b, s)


def test_steering_cap_uses_target_prediction():
    dh, dt = _tiny_dens()
    sched = E.make_schedule("euler_a", 4, eta=1.0)
    rows = []
    fn = steer_run.steering_eps_fn(dh, dt, sched, [100.0] * 4, 0.9, "steer", 0, (1, 4, 8, 8), rows)
    steered = E.generate(dh, sched, 3, (1, 4, 8, 8), eps_fn=fn)
    assert all(r["capped"] and r["lambda"] == 1.0 for r in rows)  # ||eps_t - eps_h|| < budget -> lam = 1
    target = E.generate(dt, sched, 3, (1, 4, 8, 8))  # eps_h + (eps_t - eps_h) = eps_t
    np.testing.assert_allclose(steered[-1], target[-1], rtol=0, atol=1e-5)
    for s in range(1, 5):
        got = E.check_step(dh, sched, 3, s, steered[s - 1], steered[s])["rel_eps"]
        assert got == pytest.approx(rows[s - 1]["ratio"], rel=1e-3) and got < 0.9 * 100


def test_e4_produce_selfcheck_and_verify_tiny(root, monkeypatch, tmp_path):
    monkeypatch.delenv("VGEN_CLIP_PATH", raising=False)  # no CLIP anywhere: the local HF cache may hold one
    monkeypatch.setattr(steer_run, "clip_snapshot_dir", lambda: str(tmp_path / "no-clip"))
    cert = cert_run.Cert(root, "A", "tiny", limit=2)
    _fake_calibration(cert, [[[0.01, 0.02, 0.02, 0.01]] * 2] * 2)
    cert.freeze_tau()
    st = steer_run.Steer(root, "A", "tiny", limit=2)
    st.produce(self_check=1)
    pr = st.pairs()[0]
    assert all(C.trajectory_done(st.traj_dir(pr["src_rank"], v)) for v in steer_run.VARIANTS)
    for v in steer_run.VARIANTS[1:]:
        u = C.read_json(st.selfcheck_unit(pr["src_rank"], v))
        assert u["max_rel_deviation"] < 1e-3, (v, u["max_rel_deviation"])
    with pytest.raises(C.RefusedError):
        steer_run.Steer(root, "B", "tiny", limit=2).produce()  # E4 trajectories come from machine A only
    stb = steer_run.Steer(root, "B", "tiny", limit=2)
    stb.verify()
    us = [C.read_json(stb.verify_unit("B", p["src_rank"], v)) for p in stb.pairs() for v in steer_run.VARIANTS]
    assert len(us) == 14 and all(u["accepted"] for u in us)  # b <= 0.9: within tau on identical hardware
    stb.score(clip_path=None)  # CLIP missing -> recorded as not available, no failure
    sc = C.read_json(stb.score_unit(pr["src_rank"]))
    assert not sc["clip_available"] and sc["clip"].startswith("not available")
    assert sc["variants"]["honest"]["psnr_vs_honest"] is None and sc["variants"]["honest"]["identical_to_honest"]
    doc = stb.summary()
    assert doc["acceptance"]["B"]["steer_b0.9"]["rate"] == 1.0


def test_e4_score_real_mode_refuses_without_clip(root, monkeypatch, tmp_path):
    monkeypatch.delenv("VGEN_CLIP_PATH", raising=False)
    monkeypatch.setattr(steer_run, "clip_snapshot_dir", lambda: str(tmp_path / "no-clip"))
    st = steer_run.Steer(root, "A", "real", need_gpu=False)
    with pytest.raises(C.RefusedError, match="CLIP"):
        st.score(clip_path=str(tmp_path / "missing"))
    assert not os.path.exists(os.path.join(st.dir, "score"))  # nothing written
    snap = tmp_path / "hub" / "snapshots" / steer_run.CLIP_REV
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    monkeypatch.setattr(steer_run, "clip_snapshot_dir", lambda: str(snap))
    path, how = steer_run.resolve_clip_path(str(tmp_path / "missing"))  # missing link -> pinned HF snapshot
    assert path == str(snap) and how.startswith("fallback") and steer_run.clip_revision(path) == steer_run.CLIP_REV


# ----------------------------------------------------------------------------------------------
# E3 report: jobs with a missing direction (PREREG 4.3)
# ----------------------------------------------------------------------------------------------
def test_e3_report_counts_partial_jobs_only_after_a_penalty(root):
    cert = cert_run.Cert(root, "A", "tiny", limit=3)
    _fake_calibration(cert, [[[0.01] * 4] * 2] * 3)
    table, sha, _ = cert.freeze_tau()  # tau = 0.03 per step
    tests = [r for r, _ in cert.jobs("test")]

    def unit(v, p, r, rel, status="ok", img=False):
        rows = [{"step": s, "t": 0, "rel_eps": rel, "rel_x": 0.0, "max_abs_x": 0.0, "finite": True}
                for s in range(1, T_TINY + 1)]
        ex = C.exceed_steps(rows, table["tau"]) if status == "ok" else None
        C.write_json(cert.unit_path("test", v, p, r),
                     {"status": status, "steps": rows if status == "ok" else [], "tau_table_sha256": sha,
                      "exceed_steps": ex, "exceed_steps_c2": C.exceed_steps(rows, table["tau_c2"]) if ex is not None else None,
                      "image_exceeds_tau_img": img if status == "ok" else None,
                      "vae_cross": {"local_max": 0.0} if status == "ok" else None})
    unit("B", "A", tests[0], 0.001)  # job 0: complete and clean
    unit("A", "B", tests[0], 0.001)
    unit("B", "A", tests[1], 0.5)  # job 1: A->B exceeds, B->A missing -> counted as a false penalty
    unit("B", "A", tests[2], 0.001)  # job 2: one clean direction, the other OOM -> not counted
    unit("A", "B", tests[2], 0.001, status="oom")
    rep = cert.report()
    assert rep["n_jobs_complete"] == 1 and rep["n_jobs_counted"] == 2
    assert rep["false_penalties"] == 1 and rep["penalized_ranks"] == [tests[1]]
    assert rep["clopper_pearson_upper_95"] == pytest.approx(C.clopper_pearson_upper(1, 2))
    assert sorted(p["rank"] for p in rep["partial_jobs"]) == [tests[1], tests[2]]
    assert rep["sensitivity_c2"]["n_jobs_counted"] == 2 and rep["image_check"]["n_jobs_counted"] == 1


# ----------------------------------------------------------------------------------------------
# Gate runner robustness: OOM markers, completeness before a verdict, prompt files
# ----------------------------------------------------------------------------------------------
def _gate_dir(tmp_path, n=2):
    out = tmp_path / "gate"
    out.mkdir()
    (out / "prompts.json").write_text(json.dumps({"source": "dry run", "prompts": [f"p{i}" for i in range(n)],
                                                  "swap_prompts": ["x"] * n, "seeds": [1] * n}))
    return out


def _gate_units(g, settings, n=2, rel=1e-5):
    for group, name in settings:
        for i in range(n):
            g.write_unit((group, "euler_a", name, i), {
                "group": group, "setting": name, "sampler": "euler_a", "prompt": i,
                "steps": [{"step": s, "rel_eps": rel if group == "benign" else 0.5} for s in (1, 2, 3)],
                "full": {"psnr": 25.0, "max_abs": 10.0}})


def test_gate_oom_guard_and_incomplete_analysis(tmp_path):
    out = _gate_dir(tmp_path)
    g = G.Runner(str(out), "sd15", "A", dry=True)
    swaps = [("swap", n) for n in G.decision_inputs("sd15")["swap"]]
    benign = [("benign", n) for n in G.decision_inputs("sd15")["benign"]]

    def boom():
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
    assert g.guarded([("benign", "euler_a", "B5")], boom) is False
    assert g.done("oom", "benign", "euler_a", "B5")
    with pytest.raises(ValueError):  # anything else propagates
        g.guarded([("benign", "euler_a", "B6")], lambda: (_ for _ in ()).throw(ValueError("bug")))
    _gate_units(g, swaps + [b for b in benign if b[1] != "B5"])
    text = G.analyze(str(out), models=("sd15",))
    assert "**判定：未完成**" in text and "benign/B5：缺 2 / 2" in text and "显存不足" in text
    _gate_units(g, [("benign", "B5")])  # a re-run completes B5 ...
    assert g.guarded([("benign", "euler_a", "B5")], lambda: None) is True
    assert not g.done("oom", "benign", "euler_a", "B5")  # ... and removes the stale marker
    text = G.analyze(str(out), models=("sd15",))
    assert "未完成" not in text.split("\n")[2] and "分离比" in text  # complete -> a verdict


def test_tsv_with_leading_quote_is_read_literally(tmp_path):
    # docs/GATE_RUNNER_CHANGES.md item 10 (2026-11-22) replaced the refusal of item 7: fields are read literally,
    # so a leading double quote stays part of the prompt in both readers
    tsv = tmp_path / "q.tsv"
    tsv.write_text('Prompt\tCategory\n"Hello" said the sign\tx\nplain\ty\n', encoding="utf-8")
    sel = G.select_prompts(str(tsv))
    assert sorted(sel["prompts"]) == sorted(['"Hello" said the sign', "plain"])
    assert C.rank_prompts(str(tsv))["prompts"] == sel["prompts"]


def test_gate_prompts_command_refuses_to_overwrite(tmp_path, monkeypatch):
    a, b = str(tmp_path / "a.tsv"), str(tmp_path / "b.tsv")
    C.make_dry_tsv(a)
    C.make_dry_tsv(b, n=505)
    out = str(tmp_path / "gate")
    for tsv in (a, a):  # first run writes, the identical re-run leaves the file alone
        monkeypatch.setattr("sys.argv", ["gate_run.py", "prompts", "--tsv", tsv, "--out", out])
        G.main()
    monkeypatch.setattr("sys.argv", ["gate_run.py", "prompts", "--tsv", b, "--out", out])
    with pytest.raises(SystemExit, match="refusing"):
        G.main()
    assert C.read_json(os.path.join(out, "prompts.json"))["prompts"] == G.select_prompts(a)["prompts"]


# ----------------------------------------------------------------------------------------------
# E2: both machines' trajectories under this machine's three verifier configs
# ----------------------------------------------------------------------------------------------
def test_e2_matrix_tiny(root):
    mx = {m: matrix_run.Matrix(root, m, "tiny", limit=1) for m in "AB"}
    for m in mx.values():
        m.produce(["sd15"], dtypes=("fp32", "bf16"))
    mx["A"].verify(["sd15"])
    r = mx["A"].jobs("sd15")[0][0]
    for v in ("A-fp16", "A-bf16", "A-fp32"):
        for p in ("A-bf16", "A-fp32", "B-bf16", "B-fp32"):
            u = C.read_json(mx["A"].unit_path("sd15", v, p, r))
            assert u["status"] == "ok" and len(u["steps"]) == T_TINY
    diag = C.read_json(mx["A"].unit_path("sd15", "A-fp32", "B-fp32", r))["summary"]["max_rel_eps"]
    off = C.read_json(mx["A"].unit_path("sd15", "A-bf16", "B-fp32", r))["summary"]["max_rel_eps"]
    assert diag < 1e-4 < off  # same dtype reproduces; bf16 recomputation of an fp32 trajectory does not
    assert len(os.listdir(os.path.join(mx["A"].dir, "verify", "sd15", "A-fp16"))) == 4
    with pytest.raises(C.RefusedError):
        mx["B"].e2b_regen()  # E2b cheats are generated on machine A only


# ----------------------------------------------------------------------------------------------
# Library fixes used by the gate runner
# ----------------------------------------------------------------------------------------------
def test_gate_unit_names_are_portable(tmp_path):
    out = tmp_path / "gate"
    out.mkdir()
    (out / "prompts.json").write_text(json.dumps({"prompts": ["a"], "swap_prompts": ["b"], "seeds": [1]}))
    g = G.Runner(str(out), "sd15", "A", dry=True)
    p = g.unit_path("swap", "euler_a", "S1:Lykon/dreamshaper-8", 0)
    assert os.path.dirname(p) == g.units and os.path.basename(p) == "swap__euler_a__S1_Lykon_dreamshaper-8__0.json"
    assert g.unit_path("benign", "euler_a", "B1", 3).endswith("benign__euler_a__B1__3.json")  # safe names unchanged
    assert g.unit_path("other", "euler_a", "synlora_0.001", 0).endswith("other__euler_a__synlora_0.001__0.json")
    g.write_unit(("other", "euler_a", "distilled:nota-ai/bk-sdm-small", 0), {"setting": "distilled:nota-ai/bk-sdm-small"})
    assert g.done("other", "euler_a", "distilled:nota-ai/bk-sdm-small", 0)
    assert g.vae_device == "cpu"


def test_random_lora_unchanged_on_cpu():
    a, b = Mo.tiny_unet(0), Mo.tiny_unet(0)
    Mo.random_lora_(a, 1e-2, rank=8, seed=1234)
    g = torch.Generator().manual_seed(1234)  # the original (pre-fix) formula
    with torch.no_grad():
        for name, m in b.named_modules():
            if isinstance(m, torch.nn.Linear) and any(name.endswith(t) for t in ("to_q", "to_k", "to_v", "to_out.0")):
                w = m.weight.data
                d = torch.randn(w.shape[0], 8, generator=g) @ torch.randn(8, w.shape[1], generator=g)
                d = d * (1e-2 * w.float().norm() / d.norm())
                m.weight.data = (w.float() + d).to(w.dtype)
    for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert ka == kb and torch.equal(va, vb), ka


def test_clopper_pearson_and_bootstrap():
    assert C.clopper_pearson_upper(0, 300) == pytest.approx(1 - 0.05 ** (1 / 300), abs=1e-9)
    ub = C.clopper_pearson_upper(3, 300)
    assert C.binom_cdf(3, 300, ub) == pytest.approx(0.05, abs=1e-6) and 0.01 < ub < 0.05
    ci = C.bootstrap_median_ci([1.0, 2.0, 3.0, 4.0, 100.0], reps=2000)
    assert ci["median"] == 3.0 and ci["lo"] <= 3.0 <= ci["hi"]


def test_smoke_projection_uses_plans():
    items = [{"model": m, "item": "R", "status": "ok", "s_per_cfg_median": 0.01, "load_s": 10.0} for m in ("sd15", "sdxl")]
    dec = {m: {"device_fp32_s": 0.1, "cpu_fp32_s": 5.0} for m in ("sd15", "sdxl")}
    p = smoke_run.project("A", items, dec, "cpu")
    stages = {s["stage"] for s in p["stages"]}
    assert {"gate_sd15", "gate_sdxl", "e3_test_verify", "e2_verify_sdxl", "e2b_regen", "e4_produce"} <= stages
    calls = sum(sum(s["calls"].values()) for s in p["stages"])
    assert calls == 222420  # A: gate 2 x 80250 + E3 21600 + E2 18900 + E2b 9300 + E4 12120
    assert p["total_hours_gate_decode_cpu"] > p["total_hours_gate_decode_cuda"] > 0
    assert sum(sum(s["calls"].values()) for s in smoke_run.all_plans("B")) == 72000

"""Known-answer and detection tests for samplers, the denoiser wrapper and single-step checks.
Uses tiny random UNets/VAEs (no downloads, CPU only)."""
import numpy as np
import pytest
import torch

from vgen.engine import (ComputeSettings, GuidedDenoiser, apply_step, check_initial_state, check_step,
                         configure_unet, generate, image_errors, implied_eps, initial_state, make_schedule,
                         sd_alphas_cumprod)
from vgen.models import decode, tiny_cond, tiny_unet, tiny_vae
from vgen.spec import derive_gaussian

SHAPE = (1, 4, 8, 8)
CS = ComputeSettings(threads=1)


def make_den(seed=0, prompt="a red cube", cs=CS, guidance=5.0, sdxl=False, unet=None):
    unet = configure_unet(unet if unet is not None else tiny_unet(seed, sdxl=sdxl), cs)
    return GuidedDenoiser(unet, tiny_cond(prompt, sdxl), tiny_cond("", sdxl), guidance, cs)


# ---------------------------------------------------------------------------------------------
# Samplers vs diffusers (independent implementation)
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("eta", [0.0, 1.0])
@pytest.mark.parametrize("T", [10, 20, 50])
def test_ddim_matches_diffusers(eta, T):
    from diffusers import DDIMScheduler

    ref = DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", clip_sample=False,
                        set_alpha_to_one=False, steps_offset=1, timestep_spacing="leading")
    np.testing.assert_array_equal(ref.alphas_cumprod.numpy().astype(np.float64), sd_alphas_cumprod())
    ref.set_timesteps(T)
    mine = make_schedule("ddim", T, eta=eta)
    assert [int(t) for t in ref.timesteps] == [c.t for c in mine.steps]
    rng = np.random.default_rng(T)
    for s, t in enumerate(ref.timesteps, start=1):
        x, e, z = (rng.standard_normal(SHAPE).astype(np.float32) for _ in range(3))
        out_ref = ref.step(torch.from_numpy(e), t, torch.from_numpy(x), eta=eta,
                           variance_noise=torch.from_numpy(z) if eta > 0 else None).prev_sample.numpy()
        out = apply_step(x, e, z if eta > 0 else None, mine.coef(s))
        np.testing.assert_allclose(out, out_ref, rtol=1e-5, atol=2e-6)
        if eta > 0:
            assert mine.coef(s).c > 0
        np.testing.assert_allclose(implied_eps(x, out, z if eta > 0 else None, mine.coef(s)), e, atol=1e-4)


@pytest.mark.parametrize("T", [10, 30])
def test_euler_ancestral_matches_diffusers(T, monkeypatch):
    import diffusers.schedulers.scheduling_euler_ancestral_discrete as mod
    from diffusers import EulerAncestralDiscreteScheduler

    ref = EulerAncestralDiscreteScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                                          steps_offset=1, timestep_spacing="leading")
    ref.set_timesteps(T)
    mine = make_schedule("euler_a", T, eta=1.0)
    assert [int(t) for t in ref.timesteps] == [c.t for c in mine.steps]
    assert abs(float(ref.init_noise_sigma) - mine.init_scale) < 1e-4 * mine.init_scale
    rng = np.random.default_rng(T)
    for s, t in enumerate(ref.timesteps, start=1):
        co = mine.coef(s)
        x = (rng.standard_normal(SHAPE) * 3).astype(np.float32)
        e, z = (rng.standard_normal(SHAPE).astype(np.float32) for _ in range(2))
        xin = ref.scale_model_input(torch.from_numpy(x), t).numpy()
        np.testing.assert_allclose(xin, x * co.c_in, rtol=1e-6, atol=1e-7)
        monkeypatch.setattr(mod, "randn_tensor", lambda *a, _z=z, **k: torch.from_numpy(_z))
        out_ref = ref.step(torch.from_numpy(e), t, torch.from_numpy(x)).prev_sample.numpy()
        np.testing.assert_allclose(apply_step(x, e, z, co), out_ref, rtol=1e-5, atol=2e-5)
    assert mine.coef(T).c == 0.0  # last step lands on sigma = 0 without noise


# ---------------------------------------------------------------------------------------------
# Honest prover: every step re-verifies exactly under identical settings
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sampler,eta", [("ddim", 0.0), ("ddim", 1.0), ("euler_a", 1.0)])
@pytest.mark.parametrize("sdxl", [False, True])
def test_honest_trace_verifies_exactly(sampler, eta, sdxl):
    den = make_den(sdxl=sdxl)
    sched = make_schedule(sampler, 8, eta=eta)
    states = generate(den, sched, 42, SHAPE)
    assert len(states) == 9 and all(s.dtype == np.float32 for s in states)
    assert float(np.std(states[-1])) > 1e-3  # the tiny net actually does something
    assert check_initial_state(sched, 42, states[0]) == 0.0
    for s in range(1, 9):
        r = check_step(den, sched, 42, s, states[s - 1], states[s])
        assert r["max_abs_x"] == 0.0 and r["rel_x"] == 0.0
        assert r["rel_eps"] < 1e-4  # float32 storage floor: rounding of x_next divided by |b| (small at t=1)


def test_compute_variants_are_close_and_bf16_is_looser():
    sched = make_schedule("ddim", 6)
    states = generate(make_den(), sched, 1, SHAPE)
    errs = {}
    for name, cs in {"split_cfg": ComputeSettings(threads=1, cfg_batched=False),
                     "batch_pad": ComputeSettings(threads=1, batch_pad=3),
                     "classic_attn": ComputeSettings(threads=1, attn="classic"),
                     "sdpa_math": ComputeSettings(threads=1, attn="sdpa_math"),
                     "threads4": ComputeSettings(threads=4),
                     "bf16": ComputeSettings(threads=1, dtype="bfloat16")}.items():
        den = make_den(cs=cs)
        errs[name] = max(check_step(den, sched, 1, s, states[s - 1], states[s])["rel_eps"] for s in range(1, 7))
    for k in ("split_cfg", "batch_pad", "classic_attn", "sdpa_math", "threads4"):
        assert errs[k] < 1e-4, (k, errs)
    assert 1e-4 < errs["bf16"] < 0.2, errs


# ---------------------------------------------------------------------------------------------
# Cheating provers are caught by single-step checks
# ---------------------------------------------------------------------------------------------
def all_steps(den, sched, seed, states):
    return [check_step(den, sched, seed, s, states[s - 1], states[s])["rel_eps"] for s in range(1, sched.num_steps + 1)]


def test_model_swap_detected_at_every_step():
    sched = make_schedule("ddim", 8)
    cheat = generate(make_den(seed=1), sched, 5, SHAPE)  # different weights
    errs = all_steps(make_den(seed=0), sched, 5, cheat)
    assert min(errs) > 0.05, errs


def test_prompt_swap_detected():
    sched = make_schedule("ddim", 8)
    cheat = generate(make_den(prompt="an advert"), sched, 5, SHAPE)
    assert min(all_steps(make_den(prompt="a red cube"), sched, 5, cheat)) > 1e-3


def test_step_skipping_detected_only_on_skipped_steps():
    sched = make_schedule("ddim", 8)
    den = make_den()
    cache = {}

    def lazy_eps(s, x):  # reuse the previous network output on even steps (50 % compute)
        co = sched.coef(s)
        if s % 2 == 0:
            return cache["eps"]
        cache["eps"] = den(x, co.t, co.c_in)
        return cache["eps"]

    cheat = generate(den, sched, 9, SHAPE, eps_fn=lazy_eps)
    errs = all_steps(den, sched, 9, cheat)
    for s, e in enumerate(errs, start=1):
        assert (e > 1e-3) if s % 2 == 0 else (e < 1e-4), (s, errs)


def test_tampered_state_flags_adjacent_steps():
    sched = make_schedule("ddim", 8)
    den = make_den()
    states = generate(den, sched, 3, SHAPE)
    bad = list(states)
    bad[4] = bad[4] + np.float32(1e-2) * derive_gaussian(0, "tamper", 0, SHAPE)
    errs = all_steps(den, sched, 3, bad)
    for s, e in enumerate(errs, start=1):
        assert (e > 1e-3) if s in (4, 5) else (e < 1e-4), (s, errs)


@pytest.mark.parametrize("sampler", ["ddim_eta1", "euler_a"])
def test_noise_not_from_seed_detected(sampler):
    sched = make_schedule("ddim", 8, eta=1.0) if sampler == "ddim_eta1" else make_schedule("euler_a", 8, eta=1.0)
    den = make_den()
    honest_wrong_seed = generate(den, sched, 11, SHAPE)  # all randomness from seed 11 ...
    states = [initial_state(sched, 10, SHAPE)] + honest_wrong_seed[1:]  # ... but claims seed 10 for x_T
    errs = all_steps(den, sched, 10, states)
    assert min(errs[1:-1]) > 1e-2, errs  # every stochastic step fails (last euler step has no noise)


def test_initial_state_not_from_seed_detected():
    sched = make_schedule("ddim", 4)
    assert check_initial_state(sched, 1, initial_state(sched, 2, SHAPE)) > 0.5


# ---------------------------------------------------------------------------------------------
# Final VAE decode check
# ---------------------------------------------------------------------------------------------
def test_vae_check_catches_local_patch_not_global_rounding():
    vae = tiny_vae()
    latent = derive_gaussian(4, "latent", 0, SHAPE)
    img = decode(vae, latent, 0.18215)
    assert img.shape == (16, 16, 3) and img.dtype == np.uint8
    assert image_errors(img, decode(vae, latent, 0.18215))["max_abs"] == 0.0
    noisy = np.clip(img.astype(np.int16) + np.random.default_rng(0).integers(-1, 2, img.shape), 0, 255).astype(np.uint8)
    e = image_errors(img, noisy, patch=4)
    assert e["max_abs"] <= 1 and e["local_max"] <= 1
    patched = img.copy()
    patched[4:8, 8:12] = 255 - patched[4:8, 8:12] // 8  # a 4x4 "logo"
    e = image_errors(img, patched, patch=4)
    assert e["local_max"] > 50
    assert e["mean_abs"] < e["local_max"] / 8  # global averages dilute the local edit

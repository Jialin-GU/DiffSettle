"""Stateless samplers, the guided denoiser, trajectory generation and single-step checks.

Canonical form used by prover and verifier alike: latents are float32; every denoising step is
    eps    = denoiser(c_in * x, t)                    (network part, any dtype/kernel)
    x_next = a * x + b * eps + c * z_s               (float64 arithmetic, rounded to float32)
with z_s = derive_gaussian(seed, "step", s) for stochastic samplers. Because the update is linear
in eps, a verifier can recover the eps the prover must have used from two committed states and
compare it with its own recomputation (`rel_eps`), which normalises the error per step.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
import torch

from .spec import derive_gaussian

EpsFn = Callable[[int, np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------------------------
def sd_alphas_cumprod(beta_start: float = 0.00085, beta_end: float = 0.012, n: int = 1000) -> np.ndarray:
    """scaled_linear schedule of SD1.x / SDXL, computed in float32 exactly like diffusers."""
    betas = torch.linspace(beta_start**0.5, beta_end**0.5, n, dtype=torch.float32) ** 2
    return torch.cumprod(1.0 - betas, dim=0).numpy().astype(np.float64)


@dataclass(frozen=True)
class StepCoef:
    t: int  # timestep passed to the network
    c_in: float  # network input scale
    a: float
    b: float
    c: float


@dataclass(frozen=True)
class Schedule:
    sampler: str
    num_steps: int
    eta: float
    init_scale: float
    steps: tuple[StepCoef, ...] = field(repr=False)

    @property
    def stochastic(self) -> bool:
        return any(st.c != 0.0 for st in self.steps)

    def coef(self, s: int) -> StepCoef:
        """Coefficients of 1-based step s."""
        if not 1 <= s <= self.num_steps:
            raise IndexError(s)
        return self.steps[s - 1]

    def describe(self) -> dict:
        return {"sampler": self.sampler, "num_steps": self.num_steps, "eta": self.eta,
                "timesteps": [st.t for st in self.steps], "spacing": "leading", "steps_offset": 1}


def make_schedule(sampler: str, num_steps: int, eta: float = 0.0,
                  alphas_cumprod: np.ndarray | None = None, steps_offset: int = 1) -> Schedule:
    ac = sd_alphas_cumprod() if alphas_cumprod is None else np.asarray(alphas_cumprod, np.float64)
    n_train = len(ac)
    ratio = n_train // num_steps
    ts = (np.arange(num_steps) * ratio)[::-1] + steps_offset  # "leading" spacing (SD configs)
    steps = []
    if sampler == "ddim":
        final_ac = ac[0]  # set_alpha_to_one = False in the SD scheduler configs
        for t in ts:
            a_t = ac[t]
            prev = t - ratio
            a_p = ac[prev] if prev >= 0 else final_ac
            var = (1.0 - a_p) / (1.0 - a_t) * (1.0 - a_t / a_p)
            sig = eta * math.sqrt(var)
            a = math.sqrt(a_p / a_t)
            b = math.sqrt(1.0 - a_p - sig**2) - math.sqrt(a_p * (1.0 - a_t) / a_t)
            steps.append(StepCoef(int(t), 1.0, a, b, sig))
        init_scale = 1.0
    elif sampler == "euler_a":
        if eta != 1.0:
            raise ValueError("euler_a is implemented for eta = 1 only")
        sig = np.sqrt((1.0 - ac[ts]) / ac[ts])
        sig_next = np.append(sig[1:], 0.0)
        for t, s, sn in zip(ts, sig, sig_next):
            up = math.sqrt(sn**2 * (s**2 - sn**2) / s**2)
            down = math.sqrt(sn**2 - up**2)
            steps.append(StepCoef(int(t), 1.0 / math.sqrt(s**2 + 1.0), 1.0, down - s, up))
        init_scale = math.sqrt(float(sig[0]) ** 2 + 1.0)  # diffusers' init_noise_sigma for "leading" spacing
    else:
        raise ValueError(f"unknown sampler {sampler}")
    return Schedule(sampler, num_steps, eta, init_scale, tuple(steps))


# ---------------------------------------------------------------------------------------------
# Step arithmetic (shared by prover and verifier)
# ---------------------------------------------------------------------------------------------
def step_noise(sched: Schedule, seed: int, s: int, shape) -> np.ndarray | None:
    return derive_gaussian(seed, "step", s, tuple(shape)) if sched.coef(s).c != 0.0 else None


def apply_step(x: np.ndarray, eps: np.ndarray, z: np.ndarray | None, co: StepCoef) -> np.ndarray:
    out = co.a * x.astype(np.float64) + co.b * eps.astype(np.float64)
    if co.c != 0.0:
        out += co.c * z.astype(np.float64)
    return out.astype(np.float32)


def implied_eps(x: np.ndarray, x_next: np.ndarray, z: np.ndarray | None, co: StepCoef) -> np.ndarray:
    r = x_next.astype(np.float64) - co.a * x.astype(np.float64)
    if co.c != 0.0:
        r -= co.c * z.astype(np.float64)
    return r / co.b


def initial_state(sched: Schedule, seed: int, shape) -> np.ndarray:
    z = derive_gaussian(seed, "init", 0, tuple(shape)).astype(np.float64)
    return (sched.init_scale * z).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# Compute settings and the guided denoiser
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ComputeSettings:
    dtype: str = "float32"  # float32 | float16 | bfloat16
    attn: str = "sdpa"  # sdpa | sdpa_math | sdpa_flash | sdpa_efficient | classic
    cfg_batched: bool = True  # uncond+cond in one batch, or two calls
    batch_pad: int = 0  # extra unrelated samples in the batch (per CFG branch)
    threads: int = 8  # CPU intra-op threads
    tf32: bool = False  # CUDA only
    device: str = "cpu"

    def as_dict(self) -> dict:
        return asdict(self)


_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def configure_unet(unet: torch.nn.Module, cs: ComputeSettings) -> torch.nn.Module:
    """Move/cast the network and pick the attention implementation. Mutates `unet`."""
    from diffusers.models.attention_processor import AttnProcessor, AttnProcessor2_0

    unet.to(device=cs.device, dtype=_DTYPES[cs.dtype])
    unet.set_attn_processor(AttnProcessor() if cs.attn == "classic" else AttnProcessor2_0())
    return unet


def _sdpa_context(attn: str):
    if attn in ("sdpa", "classic"):
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel

    backend = {"sdpa_math": SDPBackend.MATH, "sdpa_flash": SDPBackend.FLASH_ATTENTION,
               "sdpa_efficient": SDPBackend.EFFICIENT_ATTENTION}[attn]
    return sdpa_kernel(backend)


def _apply_runtime(cs: ComputeSettings) -> None:
    torch.set_num_threads(cs.threads)
    if cs.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = cs.tf32
        torch.backends.cudnn.allow_tf32 = cs.tf32


def _to(d: dict, device, dtype) -> dict:
    return {k: (v.to(device, dtype) if torch.is_tensor(v) else _to(v, device, dtype)) for k, v in d.items()}


def _cat_cond(conds: list[dict]) -> dict:
    out = {"encoder_hidden_states": torch.cat([c["encoder_hidden_states"] for c in conds])}
    if conds[0].get("added_cond_kwargs"):
        out["added_cond_kwargs"] = {k: torch.cat([c["added_cond_kwargs"][k] for c in conds])
                                    for k in conds[0]["added_cond_kwargs"]}
    return out


class GuidedDenoiser:
    """Classifier-free-guided noise prediction for one latent: eps(x, t)."""

    def __init__(self, unet, cond: dict, uncond: dict, guidance: float, cs: ComputeSettings,
                 controlnet=None, control_image: torch.Tensor | None = None, control_scale: float = 1.0):
        self.unet, self.cs, self.guidance = unet, cs, float(guidance)
        dt = _DTYPES[cs.dtype]
        self.cond, self.uncond = _to(cond, cs.device, dt), _to(uncond, cs.device, dt)
        self.controlnet, self.control_scale = controlnet, control_scale
        self.control_image = None if control_image is None else control_image.to(cs.device, dt)
        self.calls = 0

    def _net(self, x: torch.Tensor, t: int, cond: dict) -> torch.Tensor:
        kw = {}
        if self.controlnet is not None:
            img = self.control_image.expand(x.shape[0], -1, -1, -1)
            down, mid = self.controlnet(x, t, encoder_hidden_states=cond["encoder_hidden_states"],
                                        controlnet_cond=img, conditioning_scale=self.control_scale,
                                        return_dict=False)
            kw = {"down_block_additional_residuals": down, "mid_block_additional_residual": mid}
        self.calls += x.shape[0]
        return self.unet(x, t, **cond, **kw).sample

    @torch.no_grad()
    def __call__(self, x: np.ndarray, t: int, c_in: float) -> np.ndarray:
        _apply_runtime(self.cs)
        dt = _DTYPES[self.cs.dtype]
        xin = torch.from_numpy((x.astype(np.float64) * c_in).astype(np.float32)).to(self.cs.device, dt)
        n = xin.shape[0]
        if self.cs.batch_pad:
            # unrelated samples sharing the batch (fixed filler; only the kernels' shapes matter)
            pad = torch.from_numpy(derive_pad(xin.shape, self.cs.batch_pad)).to(self.cs.device, dt)
            xin = torch.cat([xin, pad])
        rep = xin.shape[0]
        with _sdpa_context(self.cs.attn):
            if self.cs.cfg_batched:
                conds = [self.uncond] * rep + [self.cond] * rep
                out = self._net(torch.cat([xin, xin]), t, _cat_cond(conds)).float()
                e_u, e_c = out[:n], out[rep:rep + n]
            else:
                e_u = self._net(xin, t, _cat_cond([self.uncond] * rep)).float()[:n]
                e_c = self._net(xin, t, _cat_cond([self.cond] * rep)).float()[:n]
        e = e_u.double().cpu() + self.guidance * (e_c.double().cpu() - e_u.double().cpu())
        return e.numpy().astype(np.float32)


def derive_pad(shape, k: int) -> np.ndarray:
    return derive_gaussian(0, "batch-pad", k, (k,) + tuple(shape[1:]))


# ---------------------------------------------------------------------------------------------
# Prover: generate a trajectory (states[0] = x_T ... states[T] = clean latent)
# ---------------------------------------------------------------------------------------------
def generate(den: Callable, sched: Schedule, seed: int, shape, eps_fn: EpsFn | None = None) -> list[np.ndarray]:
    """eps_fn(s, x) overrides the network call (used to model cheating provers)."""
    x = initial_state(sched, seed, shape)
    states = [x]
    for s in range(1, sched.num_steps + 1):
        co = sched.coef(s)
        eps = eps_fn(s, x) if eps_fn is not None else den(x, co.t, co.c_in)
        x = apply_step(x, eps, step_noise(sched, seed, s, shape), co)
        states.append(x)
    return states


# ---------------------------------------------------------------------------------------------
# Verifier: recompute one step from the committed input state
# ---------------------------------------------------------------------------------------------
def rel_l2(ref: np.ndarray, other: np.ndarray) -> float:
    ref64 = ref.astype(np.float64)
    den = float(np.linalg.norm(ref64))
    return float(np.linalg.norm(ref64 - other.astype(np.float64))) / max(den, 1e-30)


def check_step(den: Callable, sched: Schedule, seed: int, s: int,
               x_in: np.ndarray, x_out: np.ndarray) -> dict:
    co = sched.coef(s)
    z = step_noise(sched, seed, s, x_in.shape)
    eps_rec = den(x_in, co.t, co.c_in)
    eps_claim = implied_eps(x_in, x_out, z, co)
    x_rec = apply_step(x_in, eps_rec, z, co)
    return {"step": s, "t": co.t,
            "rel_eps": rel_l2(eps_rec, eps_claim),
            "rel_x": rel_l2(x_rec, x_out),
            "max_abs_x": float(np.max(np.abs(x_rec.astype(np.float64) - x_out.astype(np.float64))))}


def check_initial_state(sched: Schedule, seed: int, x0: np.ndarray) -> float:
    """Max abs deviation of the committed x_T from the seed-derived one (should be 0)."""
    return float(np.max(np.abs(initial_state(sched, seed, x0.shape).astype(np.float64) - x0.astype(np.float64))))


# ---------------------------------------------------------------------------------------------
# Image comparison for the final VAE-decode check
# ---------------------------------------------------------------------------------------------
def image_errors(ref: np.ndarray, img: np.ndarray, patch: int = 8) -> dict:
    """ref/img: uint8 HxWxC. local_max = largest per-patch mean abs error (in 0..255 levels)."""
    d = np.abs(ref.astype(np.int16) - img.astype(np.int16)).astype(np.float64)
    h, w = d.shape[:2]
    hp, wp = h // patch, w // patch
    tiles = d[:hp * patch, :wp * patch].reshape(hp, patch, wp, patch, -1).mean(axis=(1, 3, 4))
    mse = float(np.mean(d**2))
    return {"max_abs": float(d.max()), "local_max": float(tiles.max()), "mean_abs": float(d.mean()),
            "psnr": float("inf") if mse == 0 else 10.0 * math.log10(255.0**2 / mse)}

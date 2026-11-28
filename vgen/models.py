"""Model loading (local, read-only, offline), text conditioning, VAE decode, tiny test models and
the weight transforms used to model cheating provers in the CPU pilot."""
from __future__ import annotations

import contextlib
import hashlib
import os

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never download implicitly

HF_HUB = r"F:\ai-cache\huggingface\hub"
SD15_DIR = HF_HUB + r"\models--stable-diffusion-v1-5--stable-diffusion-v1-5\snapshots\451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
SDXL_DIR = HF_HUB + r"\models--stabilityai--stable-diffusion-xl-base-1.0\snapshots\462165984030d82259a11f4367a4eed129e94a7b"
SD15_CONTROLNET_CANNY = HF_HUB + r"\models--lllyasviel--control_v11p_sd15_canny"

SD15_LATENT_SCALE = 0.18215
SDXL_LATENT_SCALE = 0.13025


# ---------------------------------------------------------------------------------------------
# Real models (diffusers format, local snapshot)
# ---------------------------------------------------------------------------------------------
def load_unet(model_dir: str, variant: str | None = None):
    from diffusers import UNet2DConditionModel

    return UNet2DConditionModel.from_pretrained(model_dir, subfolder="unet", variant=variant,
                                                torch_dtype=torch.float32, local_files_only=True).eval()


def load_vae(model_dir: str, variant: str | None = None):
    from diffusers import AutoencoderKL

    return AutoencoderKL.from_pretrained(model_dir, subfolder="vae", variant=variant,
                                         torch_dtype=torch.float32, local_files_only=True).eval()


def load_controlnet(repo_dir: str):
    from diffusers import ControlNetModel

    snap = os.path.join(repo_dir, "snapshots")
    path = os.path.join(snap, sorted(os.listdir(snap))[0])
    return ControlNetModel.from_pretrained(path, torch_dtype=torch.float32, local_files_only=True).eval()


@torch.no_grad()
def encode_sd15(prompts: list[str], model_dir: str = SD15_DIR) -> list[dict]:
    """CLIP-L last hidden state, 77 tokens, float32 (negative prompt = "" handled by caller)."""
    from transformers import CLIPTextModel, CLIPTokenizer

    tok = CLIPTokenizer.from_pretrained(model_dir, subfolder="tokenizer", local_files_only=True)
    te = CLIPTextModel.from_pretrained(model_dir, subfolder="text_encoder", torch_dtype=torch.float32,
                                       local_files_only=True).eval()
    out = []
    for p in prompts:
        ids = tok(p, padding="max_length", max_length=tok.model_max_length, truncation=True,
                  return_tensors="pt").input_ids
        out.append({"encoder_hidden_states": te(ids)[0].float()})
    del te
    return out


@torch.no_grad()
def encode_sdxl(prompts: list[str], height: int, width: int, model_dir: str = SDXL_DIR) -> list[dict]:
    """SDXL conditioning: concat of penultimate states of both encoders + pooled + time ids.
    Empty prompt -> zeros (force_zeros_for_empty_prompt in the SDXL config)."""
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    tok1 = CLIPTokenizer.from_pretrained(model_dir, subfolder="tokenizer", local_files_only=True)
    tok2 = CLIPTokenizer.from_pretrained(model_dir, subfolder="tokenizer_2", local_files_only=True)
    te1 = CLIPTextModel.from_pretrained(model_dir, subfolder="text_encoder", variant="fp16",
                                        torch_dtype=torch.float32, local_files_only=True).eval()
    te2 = CLIPTextModelWithProjection.from_pretrained(model_dir, subfolder="text_encoder_2", variant="fp16",
                                                      torch_dtype=torch.float32, local_files_only=True).eval()
    time_ids = torch.tensor([[height, width, 0, 0, height, width]], dtype=torch.float32)
    out = []
    for p in prompts:
        if p == "":
            out.append({"encoder_hidden_states": torch.zeros(1, 77, 2048),
                        "added_cond_kwargs": {"text_embeds": torch.zeros(1, 1280), "time_ids": time_ids}})
            continue
        hs = []
        for tok, te in ((tok1, te1), (tok2, te2)):
            ids = tok(p, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids
            o = te(ids, output_hidden_states=True)
            hs.append(o.hidden_states[-2])
            pooled = o[0]
        out.append({"encoder_hidden_states": torch.cat(hs, dim=-1).float(),
                    "added_cond_kwargs": {"text_embeds": pooled.float(), "time_ids": time_ids}})
    del te1, te2
    return out


@contextlib.contextmanager
def no_tf32(device):
    """Disable TF32 for the enclosed CUDA work (restored afterwards); no-op on CPU.
    An fp32 VAE decode on CUDA must not silently use TF32 (cudnn.allow_tf32 defaults to True)."""
    if torch.device(device).type != "cuda":
        yield
        return
    saved = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


@torch.no_grad()
def decode(vae, latent: np.ndarray, scale: float, dtype: torch.dtype = torch.float32) -> np.ndarray:
    """Latent (1,4,h,w) float32 -> uint8 HxWx3, following the diffusers image post-processing.
    Runs on whatever device the VAE lives on (CPU behaviour unchanged); TF32 is off during a CUDA decode."""
    vae.to(dtype)
    dev = next(vae.parameters()).device
    z = torch.from_numpy((latent.astype(np.float64) / scale).astype(np.float32)).to(dev, dtype)
    with no_tf32(dev):
        img = vae.decode(z).sample.float()
    img = (img / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    return (img * 255).round().astype(np.uint8)


def file_sha256(path: str, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------
# Tiny random models for known-answer tests (no downloads)
# ---------------------------------------------------------------------------------------------
def tiny_unet(seed: int = 0, sdxl: bool = False):
    from diffusers import UNet2DConditionModel

    torch.manual_seed(seed)
    kw = dict(sample_size=8, in_channels=4, out_channels=4, layers_per_block=1, block_out_channels=(32, 64),
              down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
              up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
              cross_attention_dim=32, attention_head_dim=8, norm_num_groups=8)
    if sdxl:
        kw.update(addition_embed_type="text_time", addition_time_embed_dim=8,
                  projection_class_embeddings_input_dim=32 + 6 * 8)
    return UNet2DConditionModel(**kw).eval()


def tiny_vae(seed: int = 0):
    from diffusers import AutoencoderKL

    torch.manual_seed(seed)
    return AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(32, 64),
                         down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2,
                         norm_num_groups=8, sample_size=16).eval()


def tiny_cond(prompt: str, sdxl: bool = False) -> dict:
    """Deterministic pseudo text embedding for a prompt (stand-in for a text encoder)."""
    g = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:8], "big"))
    c = {"encoder_hidden_states": torch.randn(1, 77, 32, generator=g)}
    if sdxl:
        c["added_cond_kwargs"] = {"text_embeds": torch.randn(1, 32, generator=g),
                                  "time_ids": torch.tensor([[64.0, 64.0, 0.0, 0.0, 64.0, 64.0]])}
    return c


# ---------------------------------------------------------------------------------------------
# Weight transforms that model cheating provers (pilot proxies; real LoRA/int8 in the gate run)
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def fake_int8_(module: torch.nn.Module) -> int:
    """Per-output-channel symmetric int8 round-to-nearest of every Linear/Conv2d weight, in place."""
    n = 0
    for m in module.modules():
        if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d)):
            w = m.weight.data
            flat = w.reshape(w.shape[0], -1)
            scale = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
            m.weight.data = (torch.round(flat / scale).clamp(-127, 127) * scale).reshape_as(w).to(w.dtype)
            n += 1
    return n


@torch.no_grad()
def random_lora_(unet: torch.nn.Module, rel: float, rank: int = 8, seed: int = 0,
                 targets: tuple[str, ...] = ("to_q", "to_k", "to_v", "to_out.0")) -> int:
    """Add a random rank-r update to attention projections, ||dW||_F = rel * ||W||_F, in place."""
    g = torch.Generator().manual_seed(seed)
    n = 0
    for name, m in unet.named_modules():
        if isinstance(m, torch.nn.Linear) and any(name.endswith(t) for t in targets):
            w = m.weight.data
            d = torch.randn(w.shape[0], rank, generator=g) @ torch.randn(rank, w.shape[1], generator=g)
            d = d.to(w.device)  # CPU generator; move the update next to the weight (no-op on CPU, needed on CUDA)
            d = d * (rel * w.float().norm() / d.norm())
            m.weight.data = (w.float() + d).to(w.dtype)
            n += 1
    return n

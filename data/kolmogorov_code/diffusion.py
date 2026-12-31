"""Autoregressive conditional diffusion models Conv, ConvAtt and ResAtt.

Adapted from the ACDM code of the TUM Physics-based Simulation group
(https://github.com/tum-pbs/autoreg-pde-diffusion, MIT License, see LICENSE-ACDM). The three models differ only in the
U-Net denoiser: Conv uses ConvNeXt blocks without attention, ConvAtt ConvNeXt blocks with attention, ResAtt ResNet
blocks with attention.
"""
import math
import os

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datasets", "kolmogorov", "models")
MEAN, STD = (0.0011139825219288468, 0.003719423431903124), (1.364427089691162, 1.357614278793335)   # velocity (u, v)
DIFFUSION_STEPS, WIDTH = 20, 64


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x) + x


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn, self.norm = fn, nn.GroupNorm(1, dim)

    def forward(self, x):
        return self.fn(self.norm(x))


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        half = self.dim // 2
        rate = torch.exp(torch.arange(half, device=time.device) * -(math.log(10000) / (half - 1)))
        phase = time[:, None] * rate[None, :]
        return torch.cat((phase.sin(), phase.cos()), dim=-1)


class ConvNextBlock(nn.Module):
    def __init__(self, dim, dim_out, time_dim=None):
        super().__init__()
        self.mlp = nn.Sequential(nn.GELU(), nn.Linear(time_dim, dim)) if time_dim else None
        self.ds_conv = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.net = nn.Sequential(nn.GroupNorm(1, dim), nn.Conv2d(dim, dim_out, 3, padding=1), nn.GELU(),
                                 nn.GroupNorm(1, dim_out), nn.Conv2d(dim_out, dim_out, 3, padding=1))
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time=None):
        h = self.ds_conv(x)
        if self.mlp is not None:
            h = h + rearrange(self.mlp(time), "b c -> b c 1 1")
        return self.net(h) + self.res_conv(x)


class ConvBlock(nn.Module):
    def __init__(self, dim, dim_out):
        super().__init__()
        self.proj, self.norm, self.act = nn.Conv2d(dim, dim_out, 3, padding=1), nn.GroupNorm(8, dim_out), nn.SiLU()

    def forward(self, x):
        return self.act(self.norm(self.proj(x)))


class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, time_dim=None):
        super().__init__()
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, dim_out)) if time_dim else None
        self.block1, self.block2 = ConvBlock(dim, dim_out), ConvBlock(dim_out, dim_out)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time=None):
        h = self.block1(x)
        if self.mlp is not None:
            h = rearrange(self.mlp(time), "b c -> b c 1 1") + h
        return self.block2(h) + self.res_conv(x)


class Attention(nn.Module):
    """Self-attention over all grid points; `linear` selects the linear-cost variant used outside the bottleneck."""

    def __init__(self, dim, linear, heads=4, dim_head=32):
        super().__init__()
        self.scale, self.heads, self.linear = dim_head ** -0.5, heads, linear
        self.to_qkv = nn.Conv2d(dim, 3 * heads * dim_head, 1, bias=False)
        out = nn.Conv2d(heads * dim_head, dim, 1)
        self.to_out = nn.Sequential(out, nn.GroupNorm(1, dim)) if linear else out

    def forward(self, x):
        height, width = x.shape[-2:]
        q, k, v = (rearrange(t, "b (h c) x y -> b h c (x y)", h=self.heads) for t in self.to_qkv(x).chunk(3, dim=1))
        if self.linear:
            q, k = q.softmax(dim=-2) * self.scale, k.softmax(dim=-1)
            context = torch.einsum("b h d n, b h e n -> b h d e", k, v)
            out = torch.einsum("b h d e, b h d n -> b h e n", context, q)
        else:
            similarity = torch.einsum("b h d i, b h d j -> b h i j", q * self.scale, k)
            similarity = similarity - similarity.amax(dim=-1, keepdim=True).detach()
            out = torch.einsum("b h i j, b h d j -> b h d i", similarity.softmax(dim=-1), v)
        return self.to_out(rearrange(out, "b h c (x y) -> b (h c) x y", x=height, y=width))


class UNet(nn.Module):
    """Three-level U-Net. Attention modules exist in all models (they are part of the weights) but Conv skips them."""

    def __init__(self, channels, architecture):
        super().__init__()
        block = ResnetBlock if architecture == "ResAtt" else ConvNextBlock
        self.attention = architecture != "Conv"
        time_dim, first = 4 * WIDTH, WIDTH // 3 * 2
        self.init_conv = nn.Conv2d(channels, first, 7, padding=3)
        self.time_mlp = nn.Sequential(TimeEmbedding(WIDTH), nn.Linear(WIDTH, time_dim), nn.GELU(), nn.Linear(time_dim, time_dim))

        def linear_attention():
            return Residual(PreNorm(WIDTH, Attention(WIDTH, linear=True)))

        self.downs = nn.ModuleList(nn.ModuleList([
            block(first if i == 0 else WIDTH, WIDTH, time_dim), block(WIDTH, WIDTH, time_dim), linear_attention(),
            nn.Conv2d(WIDTH, WIDTH, 4, 2, 1) if i < 2 else nn.Identity()]) for i in range(3))
        self.mid_block1 = block(WIDTH, WIDTH, time_dim)
        self.mid_attn = Residual(PreNorm(WIDTH, Attention(WIDTH, linear=False)))
        self.mid_block2 = block(WIDTH, WIDTH, time_dim)
        self.ups = nn.ModuleList(nn.ModuleList([
            block(2 * WIDTH, WIDTH, time_dim), block(WIDTH, WIDTH, time_dim), linear_attention(),
            nn.ConvTranspose2d(WIDTH, WIDTH, 4, 2, 1)]) for _ in range(2))
        self.final_conv = nn.Sequential(block(WIDTH, WIDTH), nn.Conv2d(WIDTH, channels, 1))

    def forward(self, x, time):
        x, t, skips = self.init_conv(x), self.time_mlp(time), []
        for block1, block2, attention, downsample in self.downs:
            x = block2(block1(x, t), t)
            x = attention(x) if self.attention else x
            skips.append(x)
            x = downsample(x)
        x = self.mid_block1(x, t)
        x = self.mid_attn(x) if self.attention else x
        x = self.mid_block2(x, t)
        for block1, block2, attention, upsample in self.ups:
            x = block2(block1(torch.cat((x, skips.pop()), dim=1), t), t)
            x = attention(x) if self.attention else x
            x = upsample(x)
        return self.final_conv(x)


class DiffusionModel(nn.Module):
    """p(next frame | current frame); frames are normalized velocities (batch, 2, 128, 128), 0.1 t.u. apart."""

    def __init__(self, architecture):
        super().__init__()
        scale = 500 / DIFFUSION_STEPS
        betas = torch.clip(torch.linspace(0.0001 * scale, 0.02 * scale, DIFFUSION_STEPS), 0.0001, 0.9999)[:, None, None, None]
        product = torch.cumprod(1.0 - betas, axis=0)
        previous = F.pad(product[:-1], (0, 0, 0, 0, 0, 0, 1, 0), value=1.0)
        self.register_buffer("betas", betas)
        self.register_buffer("sqrtRecipAlphas", torch.sqrt(1.0 / (1.0 - betas)))
        self.register_buffer("sqrtAlphasCumprod", torch.sqrt(product))
        self.register_buffer("sqrtOneMinusAlphasCumprod", torch.sqrt(1.0 - product))
        self.register_buffer("sqrtPosteriorVariance", torch.sqrt(betas * (1.0 - previous) / (1.0 - product)))
        self.unet = UNet(4, architecture)

    def training_loss(self, current, following):
        """Smooth L1 loss of the predicted noise at random diffusion steps."""
        data = torch.cat((current, following), dim=1)
        noise = torch.randn_like(data)
        t = torch.randint(0, DIFFUSION_STEPS, (len(data),), device=data.device)
        noisy = self.sqrtAlphasCumprod[t] * data + self.sqrtOneMinusAlphasCumprod[t] * noise
        return F.smooth_l1_loss(noise, self.unet(noisy, t))

    @torch.no_grad()
    def sample(self, current):
        """Draw the next frame for every batch member by conditioned reverse diffusion."""
        x = torch.randn_like(current)
        condition_noise = torch.randn_like(current)
        for i in reversed(range(DIFFUSION_STEPS)):
            t = torch.full((len(current),), i, device=current.device)
            condition = self.sqrtAlphasCumprod[t] * current + self.sqrtOneMinusAlphasCumprod[t] * condition_noise
            joint = torch.cat((condition, x), dim=1)
            mean = self.sqrtRecipAlphas[t] * (joint - self.betas[t] * self.unet(joint, t) / self.sqrtOneMinusAlphasCumprod[t])
            x = mean[:, 2:]
            if i > 0:
                x = x + self.sqrtPosteriorVariance[t] * torch.randn_like(x)
        return x


def load_model(architecture, device):
    model = DiffusionModel(architecture)
    model.load_state_dict(torch.load(os.path.join(WEIGHTS, f"{architecture}.pt"), map_location="cpu", weights_only=True))
    return model.eval().to(device)

"""Generative planner: a class-conditional diffusion model of first frames, used as a classifier.

Training (DDPM, epsilon prediction, uniform t):
    L = E_{(o, y), t, eps} || eps - eps_theta(sqrt(abar_t) o + sqrt(1 - abar_t) eps, y, t) ||^2
Classification (Diffusion Classifier, Li et al. 2023; as used by Li, Kumar & Pathak 2025):
    e_y(o) = (1/N) sum_i || eps_i - eps_theta(sqrt(abar_{t_i}) o + sqrt(1 - abar_{t_i}) eps_i, y, t_i) ||^2,
    y_hat = argmin_y e_y(o).
With uniform weights over t this is, up to weights and constants, a bound on -log p(o | y); classes are balanced, so
the prior drops out. The N noise samples (t_i, eps_i) form one fixed bank (NoiseBank), shared by both labels, every
image and every checkpoint, so all comparisons are paired. t_i is stratified: one draw in each of N equal slices of
[0, T).

The network is a small UNet in pixel space (no pretrained autoencoder: both planners are trained from scratch on the
same images). Resolutions halve twice (84 -> 42 -> 21; 64 -> 32 -> 16); self-attention at the lowest one. The label is
an embedding added to the timestep embedding; there is no label dropout, since p(o) alone is never needed.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

T_STEPS = 1000


def cosine_alpha_bar(T=T_STEPS, s=0.008):
    """abar_t for t = 0..T-1 (Nichol & Dhariwal 2021), from betas clipped at 0.999. float32 tensor (T,)."""
    x = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((x + s) / (1 + s) * math.pi / 2) ** 2
    betas = (1 - f[1:] / f[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, 0).float()


def timestep_embedding(t, dim):
    """Sinusoidal embedding of integer timesteps t (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10_000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=1)


def _norm(c):
    return nn.GroupNorm(math.gcd(c, 32), c)


def _zero(module):
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


class ResBlock(nn.Module):
    """GroupNorm-SiLU-conv twice; the embedding modulates the second normalisation (scale and shift)."""

    def __init__(self, c_in, c_out, emb_dim, dropout):
        super().__init__()
        self.in_layers = nn.Sequential(_norm(c_in), nn.SiLU(), nn.Conv2d(c_in, c_out, 3, padding=1))
        self.emb = nn.Sequential(nn.SiLU(), nn.Linear(emb_dim, 2 * c_out))
        self.norm = _norm(c_out)
        self.out_layers = nn.Sequential(nn.SiLU(), nn.Dropout(dropout), _zero(nn.Conv2d(c_out, c_out, 3, padding=1)))
        self.skip = nn.Identity() if c_in == c_out else nn.Conv2d(c_in, c_out, 1)

    def forward(self, x, emb):
        h = self.in_layers(x)
        scale, shift = self.emb(emb)[:, :, None, None].chunk(2, dim=1)
        h = self.out_layers(self.norm(h) * (1 + scale) + shift)
        return self.skip(x) + h


class Attention(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = _norm(c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = _zero(nn.Conv2d(c, c, 1))

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w).transpose(-1, -2).unbind(1)
        out = F.scaled_dot_product_attention(q, k, v)  # (b, heads, hw, c/heads)
        return x + self.proj(out.transpose(-1, -2).reshape(b, c, h, w))


class UNet(nn.Module):
    """Class-conditional epsilon-prediction UNet. Input (B, 3, H, W) in [-1, 1] with H, W divisible by 4."""

    def __init__(self, num_classes=2, ch=48, mults=(1, 2, 4), blocks=2, dropout=0.1, attn_lowest=True):
        super().__init__()
        emb_dim = 4 * ch
        self.ch = ch
        self.time_mlp = nn.Sequential(nn.Linear(ch, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.class_emb = nn.Embedding(num_classes, emb_dim)
        self.inp = nn.Conv2d(3, ch, 3, padding=1)

        chans = [ch * m for m in mults]
        self.down, skips, c = nn.ModuleList(), [ch], ch
        for level, c_out in enumerate(chans):
            lowest = level == len(chans) - 1
            for _ in range(blocks):
                self.down.append(nn.ModuleList([ResBlock(c, c_out, emb_dim, dropout)]
                                               + ([Attention(c_out)] if lowest and attn_lowest else [])))
                c = c_out
                skips.append(c)
            if not lowest:
                self.down.append(nn.ModuleList([nn.Conv2d(c, c, 3, stride=2, padding=1)]))
                skips.append(c)
        self.mid = nn.ModuleList([ResBlock(c, c, emb_dim, dropout), Attention(c), ResBlock(c, c, emb_dim, dropout)])
        self.up = nn.ModuleList()
        for level, c_out in reversed(list(enumerate(chans))):
            lowest = level == len(chans) - 1
            for _ in range(blocks + 1):
                self.up.append(nn.ModuleList([ResBlock(c + skips.pop(), c_out, emb_dim, dropout)]
                                             + ([Attention(c_out)] if lowest and attn_lowest else [])))
                c = c_out
            if level > 0:
                self.up.append(nn.ModuleList([nn.Upsample(scale_factor=2, mode="nearest"),
                                              nn.Conv2d(c, c, 3, padding=1)]))
        self.out = nn.Sequential(_norm(c), nn.SiLU(), _zero(nn.Conv2d(c, 3, 3, padding=1)))

    def forward(self, x, t, y):
        emb = self.time_mlp(timestep_embedding(t, self.ch)) + self.class_emb(y)
        h = self.inp(x)
        hs = [h]
        for layer in self.down:
            if isinstance(layer[0], ResBlock):
                h = layer[0](h, emb)
                for extra in layer[1:]:
                    h = extra(h)
            else:
                h = layer[0](h)
            hs.append(h)
        h = self.mid[2](self.mid[1](self.mid[0](h, emb)), emb)
        for layer in self.up:
            if isinstance(layer[0], ResBlock):
                h = layer[0](torch.cat([h, hs.pop()], dim=1), emb)
                for extra in layer[1:]:
                    h = extra(h)
            else:
                h = layer[1](layer[0](h))
        return self.out(h)


def diffusion_loss(model, x0, y, alpha_bar, generator=None):
    """Mean squared epsilon error at uniformly drawn t (the training objective)."""
    t = torch.randint(0, len(alpha_bar), (len(x0),), device=x0.device, generator=generator)
    eps = torch.randn(x0.shape, device=x0.device, generator=generator)
    ab = alpha_bar[t][:, None, None, None]
    pred = model(ab.sqrt() * x0 + (1 - ab).sqrt() * eps, t, y)
    return F.mse_loss(pred, eps)


class NoiseBank:
    """The fixed noise samples (t_i, eps_i), i = 1..N, used to score every image under every label.

    t_i is stratified over [0, T): one uniform draw in each of N equal slices. Built from its own seed on the CPU, so it
    is identical on every machine and for every run.
    """

    def __init__(self, n, image_shape, seed=0, T=T_STEPS):
        g = torch.Generator().manual_seed(seed)
        edges = torch.arange(n, dtype=torch.float64) * T / n
        self.t = (edges + torch.rand(n, generator=g, dtype=torch.float64) * T / n).floor().long().clamp(max=T - 1)
        self.eps = torch.randn((n, *image_shape), generator=g)
        self.seed = seed


@torch.no_grad()
def denoising_errors(model, x, alpha_bar, bank, num_classes=2, batch=128):
    """Per-sample denoising errors, float32 tensor (images, num_classes, N): mean over pixels of
    ||eps_i - eps_theta(x_t, y, t_i)||^2, with the same noisy input x_t for every label.

    batch = noisy inputs per forward pass. Memory: at 84 px about 14 MB per input under CUDA autocast (GroupNorm runs in
    float32 there; the largest single tensor is 4 MB per input), so 128 needs about 2 GB. If the GPU still runs out of
    memory, the batch is halved and the pass retried; the errors do not depend on the batch size (up to rounding).
    """
    was_training = model.training
    model.eval()
    dev = x.device
    t_all, eps_all = bank.t.to(dev), bank.eps.to(dev)
    n_img, n = len(x), len(t_all)
    ab = alpha_bar.to(dev)[t_all]
    out = torch.empty((n_img, num_classes, n), dtype=torch.float32)

    def chunk(start, size):
        idx = torch.arange(start, min(start + size, n_img * n), device=dev)
        img, smp = idx // n, idx % n
        a = ab[smp][:, None, None, None]
        eps = eps_all[smp]
        xt = a.sqrt() * x[img] + (1 - a).sqrt() * eps
        errs = [(model(xt, t_all[smp], torch.full_like(img, y)) - eps).pow(2).mean(dim=(1, 2, 3)).float().cpu()
                for y in range(num_classes)]
        return img.cpu(), smp.cpu(), errs

    start = 0
    while start < n_img * n:
        try:
            img, smp, errs = chunk(start, batch)
            oom = False
        except torch.OutOfMemoryError:
            if batch == 1:
                raise
            oom = True
        if oom:  # outside the except block, so the failed pass's tensors are already released
            batch //= 2
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"scoring: out of GPU memory; retrying with {batch} noisy inputs per pass", flush=True)
            continue
        for y, err in enumerate(errs):
            out[img, y, smp] = err
        start += len(img)
    model.train(was_training)
    return out


def score_se(err):
    """Monte Carlo standard error of each image's score difference e_A - e_B, from per-sample errors (images, 2, N)
    whose samples are in increasing t (as NoiseBank makes them). Returns two float32 tensors (images,):

    - successive differences, sqrt(sum_k (d_{k+1} - d_k)^2 / (2 N (N - 1))): removes a smooth trend of d over t, the
      main estimate for a stratified bank;
    - s_d / sqrt(N): also counts the between-stratum variance, so an upper bound.
    """
    d = (err[:, 0] - err[:, 1]).double()
    n = d.shape[1]
    succ = ((d[:, 1:] - d[:, :-1]).pow(2).sum(1) / (2 * n * (n - 1))).sqrt()
    return succ.float(), (d.std(1) / n ** 0.5).float()

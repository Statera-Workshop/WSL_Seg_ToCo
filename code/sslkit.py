"""sslkit.py - shared pieces of the Phase 3 self-supervised S checks (backbones, views with known geometry, probes).

Backbones (randomly initialised, trained here):
  ViT      ViT-Tiny style (dim 192, 3 heads), patch embedding by convolution, learned positions, [CLS] token
  ResNet   ResNet-18 basic blocks; `stride8=True` variant for dense features (stem stride 2, layer1-3, 256 ch)
Views: random resized crops done with an affine grid, so the crop geometry (theta) is known to the losses that
match locations (VICRegL, PixPro, DetCon, SoCo, ReSim).
Probes (frozen features, the same probe for the trained and the random-init reference):
  linear_probe     linear classifier on pooled features (Crop36, 36 classes), top-1
  seg_probe        1x1-conv linear segmentation head on a frozen feature map (KITTI-STEP, 19 classes), val mIoU
  ridge_probe      ridge regression (standardised), test MSE
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ backbones
class ViT(nn.Module):
    def __init__(self, img=(64, 64), patch=8, in_ch=1, dim=192, depth=12, heads=3):
        super().__init__()
        self.patch, self.dim = patch, dim
        self.gh, self.gw = img[0] // patch, img[1] // patch
        self.n = self.gh * self.gw
        self.embed = nn.Conv2d(in_ch, dim, patch, patch)
        self.pos = nn.Parameter(torch.randn(1, self.n + 1, dim) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(dim, heads, 4 * dim, 0.0, "gelu", batch_first=True,
                                                                norm_first=True) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def tokens(self, x):
        return self.embed(x).flatten(2).transpose(1, 2)                       # N P D

    def forward(self, x, mask=None, keep=None, all_layers=False):
        """mask: bool [N, P] -> masked patches replaced by the mask token (BEiT / SimMIM style).
        keep: long [N, K] -> only these patches enter the encoder (MAE style).
        Returns normed tokens [N, 1 + P (or K), D] (and the list of block outputs if all_layers)."""
        t = self.tokens(x)
        if mask is not None:
            t = torch.where(mask[..., None], self.mask_token.expand_as(t), t)
        t = t + self.pos[:, 1:]
        if keep is not None:
            t = torch.gather(t, 1, keep[..., None].expand(-1, -1, t.shape[2]))
        t = torch.cat([self.cls.expand(len(t), -1, -1) + self.pos[:, :1], t], 1)
        outs = []
        for b in self.blocks:
            t = b(t)
            outs.append(t)
        return (self.norm(t), outs) if all_layers else self.norm(t)

    @torch.no_grad()
    def features(self, x):
        t = self(x)
        return torch.cat([t[:, 0], t[:, 1:].mean(1)], 1)


class Block(nn.Module):
    def __init__(self, i, o, s):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o)
        self.c2, self.b2 = nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o)
        self.sc = nn.Sequential() if s == 1 and i == o else nn.Sequential(nn.Conv2d(i, o, 1, s, bias=False),
                                                                           nn.BatchNorm2d(o))

    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.sc(x))


class ResNet(nn.Module):
    """ResNet-18. Small-image variant (stem 3x3 stride 1, no max-pool) for 64 px crops: maps 64/32/16/8.
    stride8=True: dense variant (stem stride 2, layer1-3 only): output 256 ch at 1/8 resolution."""

    def __init__(self, in_ch=1, stride8=False):
        super().__init__()
        self.stride8 = stride8
        self.stem = nn.Sequential(nn.Conv2d(in_ch, 64, 3, 2 if stride8 else 1, 1, bias=False), nn.BatchNorm2d(64),
                                  nn.ReLU())
        self.layer1 = nn.Sequential(Block(64, 64, 1), Block(64, 64, 1))
        self.layer2 = nn.Sequential(Block(64, 128, 2), Block(128, 128, 1))
        self.layer3 = nn.Sequential(Block(128, 256, 2), Block(256, 256, 1))
        self.layer4 = None if stride8 else nn.Sequential(Block(256, 512, 2), Block(512, 512, 1))
        self.out_ch = 256 if stride8 else 512

    def forward(self, x, masks=None, all_maps=False):
        """masks: optional callable(h) -> mask at that resolution, applied after every stage (SparK)."""
        m = masks or (lambda h: 1.0)
        h = self.stem(x)
        h = h * m(h)
        maps = []
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            if layer is None:
                continue
            h = layer(h)
            h = h * m(h)
            maps.append(h)
        return maps if all_maps else h

    @torch.no_grad()
    def features(self, x):
        return self(x).mean((2, 3))


def mlp(i, h, o, bn=True):
    return nn.Sequential(nn.Linear(i, h), nn.BatchNorm1d(h) if bn else nn.Identity(), nn.ReLU(), nn.Linear(h, o))


@torch.no_grad()
def ema(teacher, student, m):
    for pt, ps in zip(teacher.parameters(), student.parameters()):
        pt.mul_(m).add_(ps.detach(), alpha=1 - m)
    for bt, bs in zip(teacher.buffers(), student.buffers()):
        bt.copy_(bs)


def byol_loss(p, z):
    return 2 - 2 * F.cosine_similarity(p, z.detach(), dim=-1).mean()


# ------------------------------------------------------------------ views with known geometry
def rand_theta(n, dev, scale=(0.4, 1.0), aspect_keep=True, flip=True, out_aspect=1.0):
    """affine theta [n, 2, 3] of a random crop in normalised coordinates of the source image.
    out_aspect = (out_w / out_h) / (src_w / src_h): 1 for square crops of square images, 0.5 for a 96x160 view
    of a 96x320 frame (the crop keeps the pixel aspect)."""
    s = torch.empty(n, device=dev).uniform_(*scale).sqrt()
    sy = s
    sx = s * out_aspect if aspect_keep else s
    sx = sx.clamp(max=1.0)
    cx = (torch.rand(n, device=dev) * 2 - 1) * (1 - sx)
    cy = (torch.rand(n, device=dev) * 2 - 1) * (1 - sy)
    fx = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0) if flip else torch.ones(n, device=dev)
    th = torch.zeros(n, 2, 3, device=dev)
    th[:, 0, 0], th[:, 0, 2], th[:, 1, 1], th[:, 1, 2] = sx * fx, cx, sy, cy
    return th


def warp(x, theta, size, mode="bilinear"):
    g = F.affine_grid(theta, (len(x), x.shape[1], *size), align_corners=False)
    return F.grid_sample(x, g, mode=mode, padding_mode="zeros", align_corners=False)


def jitter(x):
    """brightness / contrast jitter per sample; x in [-1, 1]."""
    n = len(x)
    b = (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.4
    c = 1 + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.6
    m = x.mean((1, 2, 3), keepdim=True)
    return ((x - m) * c + m + b).clamp(-1, 1)


def cell_coords(theta, h, w):
    """source-image coordinates [n, h*w, 2] of the centres of an h x w feature map of the view."""
    dev = theta.device
    ys = (torch.arange(h, device=dev) + 0.5) / h * 2 - 1
    xs = (torch.arange(w, device=dev) + 0.5) / w * 2 - 1
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    p = torch.stack([gx.flatten(), gy.flatten(), torch.ones(h * w, device=dev)], 1)   # HW 3
    return torch.einsum("nij,pj->npi", theta, p)


def src_to_view(theta, pts):
    """inverse of the crop: source coordinates [n, k, 2] -> view coordinates."""
    A, t = theta[:, :, :2], theta[:, :, 2]
    return torch.einsum("nij,nkj->nki", torch.linalg.inv(A), pts - t[:, None])


# ------------------------------------------------------------------ masks
def random_mask(n, p, ratio, dev):
    k = int(round(p * ratio))
    idx = torch.rand(n, p, device=dev).argsort(1)
    m = torch.zeros(n, p, dtype=torch.bool, device=dev)
    m.scatter_(1, idx[:, :k], True)
    return m


def block_mask(n, gh, gw, ratio, dev, rng):
    """BEiT blockwise masking: random rectangles (aspect 0.3-3.3, >= 2 patches) until ratio is reached."""
    m = torch.zeros(n, gh, gw, dtype=torch.bool)
    target = int(round(gh * gw * ratio))
    for i in range(n):
        tries = 0
        while m[i].sum() < target and tries < 50:
            tries += 1
            area = rng.uniform(2, max(2, target - m[i].sum().item()))
            asp = math.exp(rng.uniform(math.log(0.3), math.log(3.3)))
            h = max(1, min(gh, int(round(math.sqrt(area * asp)))))
            w = max(1, min(gw, int(round(math.sqrt(area / asp)))))
            t, l_ = rng.integers(0, gh - h + 1), rng.integers(0, gw - w + 1)
            m[i, t:t + h, l_:l_ + w] = True
    return m.flatten(1).to(dev)


def patchify(x, p):
    """[N, C, H, W] -> [N, (H/p)(W/p), p*p*C]"""
    n, c, h, w = x.shape
    x = x.reshape(n, c, h // p, p, w // p, p).permute(0, 2, 4, 3, 5, 1)
    return x.reshape(n, (h // p) * (w // p), p * p * c)


def norm_pix(t):
    return (t - t.mean(-1, keepdim=True)) / (t.var(-1, keepdim=True) + 1e-6).sqrt()


# ------------------------------------------------------------------ probes
@torch.no_grad()
def extract(fn, x, bs=256):
    return torch.cat([fn(x[i:i + bs]).float() for i in range(0, len(x), bs)])


def linear_probe(ftr, ytr, fte, yte, n_cls, epochs=300, seed=777):
    """full-batch linear classifier (Adam, weight decay 1e-4) on standardised features; returns test top-1."""
    torch.manual_seed(seed)
    m, s = ftr.mean(0), ftr.std(0) + 1e-6
    a, b = (ftr - m) / s, (fte - m) / s
    lin = nn.Linear(a.shape[1], n_cls).to(a.device)
    opt = torch.optim.Adam(lin.parameters(), 1e-2, weight_decay=1e-4)
    for _ in range(epochs):
        loss = F.cross_entropy(lin(a), ytr)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return (lin(b).argmax(1) == yte).float().mean().item()


def ridge_probe(ftr, ytr, fte, yte, lam=1.0):
    """ridge regression on standardised features and targets; test MSE in target-std units."""
    ftr, fte, ytr, yte = (np.asarray(v, np.float64) for v in (ftr, fte, ytr, yte))
    m, s = ftr.mean(0), ftr.std(0) + 1e-6
    my, sy = ytr.mean(0), ytr.std(0) + 1e-6
    A, B = (ftr - m) / s, (fte - m) / s
    w = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ ((ytr - my) / sy))
    return float((((B @ w) - (yte - my) / sy) ** 2).mean())


def miou(pred, y, nc=19):
    ious = []
    for c in range(nc):
        p, t = pred == c, y == c
        if t.sum() == 0:
            continue
        ious.append(((p & t).sum() / (p | t).sum()).item())
    return float(np.mean(ious))


def seg_probe(feat_fn, ch, xtr, ytr, xva, yva, dev, steps=1500, bs=16, seed=777, nc=19):
    """frozen feature map -> BN + 1x1 conv (linear) -> bilinear upsampling; CE (ignore 255); val mIoU."""
    torch.manual_seed(seed)
    head = nn.Sequential(nn.BatchNorm2d(ch), nn.Conv2d(ch, nc, 1)).to(dev)
    opt = torch.optim.Adam(head.parameters(), 1e-3)
    g = np.random.default_rng(seed)
    for _ in range(steps):
        i = torch.from_numpy(g.choice(len(xtr), bs, replace=False)).to(dev)
        with torch.no_grad():
            f = feat_fn(xtr[i])
        out = F.interpolate(head(f), size=ytr.shape[-2:], mode="bilinear", align_corners=False)
        loss = F.cross_entropy(out, ytr[i], ignore_index=255)
        opt.zero_grad()
        loss.backward()
        opt.step()
    head.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(xva), 32):
            out = F.interpolate(head(feat_fn(xva[i:i + 32])), size=yva.shape[-2:], mode="bilinear",
                                align_corners=False)
            preds.append(out.argmax(1))
    p = torch.cat(preds)
    valid = yva != 255
    return miou(p[valid], yva[valid], nc)

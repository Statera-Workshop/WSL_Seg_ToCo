"""ssl_dense.py - dense / object-level / multi-modal self-supervised learning, first-pass convergence check (S).

    python p3/ssl_dense.py --model pixpro     # pixpro detcon soco resim multimae
Pre-training: KITTI-STEP train frames (data/kstep.npz from Phase 1 segrt.py, 96 x 320 RGB, labels unused);
MultiMAE: KITTI object images with projected LiDAR depth (data/kobj_rgbd.npz from p3/prep_p3depth.py).
Evaluation: frozen features -> linear segmentation probe (BN + 1x1 conv) on KITTI-STEP train -> val, mIoU over the
19 classes. Reference: the same probe on the same architecture with random weights.
Pass: pre-training loss decreased and probe mIoU above the reference.
Backbone (registry 14.7: small): ResNet-18 dense variant (stem stride 2, layer1-3, 256 ch at 1/8: 12 x 40 for a
frame, 12 x 20 for a 96 x 160 view). MultiMAE: ViT-Tiny style (dim 192, depth 6, patch 16 -> 6 x 20 tokens).
Two views per frame: 96 x 160 random crops (scale 0.3-1 of the half-frame area, overlapping, random flip) with
known geometry. Region masks for DetCon / SoCo: per-frame k-means (8) of colour + position (unsupervised, as a
stand-in for the papers' Felzenszwalb / selective-search proposals).
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import DATA, finish, loss_decreased, make_run, seed  # noqa: E402
from sslkit import ResNet, ViT, byol_loss, cell_coords, ema, jitter, patchify, seg_probe, src_to_view, warp  # noqa

NOTES = {
    "pixpro": "PixPro (Xie et al. 2021): pixel propagation module (sharpened cosine similarity, gamma 2, 1x1 "
              "transform) on the online map vs the momentum target; positive pixel pairs = source-image distance "
              "< 0.7 cell; momentum 0.99. Workshop: ResNet-18 layer3 map (paper: ResNet-50 C5 + FPN option)",
    "detcon": "DetCon-B (Henaff et al. 2021): BYOL on mask-pooled features; masks = per-frame k-means regions "
              "(paper: Felzenszwalb / MCG), up to 8 masks present in both views",
    "soco": "SoCo (Wei et al. 2021): BYOL on RoIAlign features of object boxes seen in both views; boxes = "
            "bounding boxes of the k-means regions (paper: selective search), single level (no FPN)",
    "resim": "ReSim (Xiao et al. 2021): a random window inside the overlap of the two views, RoIAlign on the "
             "layer3 map, InfoNCE (tau 0.2) across the batch against a momentum encoder + global InfoNCE. "
             "Workshop: one level (paper: several FPN levels), in-batch negatives (no queue)",
    "multimae": "MultiMAE (Bachmann et al. 2022): RGB + LiDAR depth, patch 16, 1/4 of all tokens visible "
                "(split across modalities by Dirichlet(1)), shared encoder, one cross-attention + one self-attention "
                "decoder per modality; RGB normalised pixels, depth (log metres) only on pixels with a LiDAR return. "
                "Workshop: depth = sparse projected LiDAR (paper: pseudo labels), no semantic modality",
}
H, W, VW = 96, 320, 160


def to_x(u8):
    return u8.permute(0, 3, 1, 2).float().div(127.5).sub(1)


def view_pair(n, dev):
    """two overlapping 96 x 160 crops of a 96 x 320 frame (theta in source normalised coordinates)."""
    s = torch.empty(n, device=dev).uniform_(0.3, 1.0).sqrt()
    th = []
    for k in range(2):
        sk = (s * torch.empty(n, device=dev).uniform_(0.85, 1.15)).clamp(0.4, 1.0)
        sx, sy = sk * 0.5, sk
        if k == 0:
            cx = (torch.rand(n, device=dev) * 2 - 1) * (1 - sx)
            cy = (torch.rand(n, device=dev) * 2 - 1) * (1 - sy)
            c0x, c0y = cx, cy
        else:
            cx = (c0x + (torch.rand(n, device=dev) - 0.5) * sx).clamp(-(1 - sx), 1 - sx)
            cy = (c0y + (torch.rand(n, device=dev) - 0.5) * sy).clamp(-(1 - sy), 1 - sy)
        fx = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
        t = torch.zeros(n, 2, 3, device=dev)
        t[:, 0, 0], t[:, 0, 2], t[:, 1, 1], t[:, 1, 2] = sx * fx, cx, sy, cy
        th.append(t)
    return th


@torch.no_grad()
def regions(x, k=8, iters=8):
    """per-frame k-means of (colour, position) on a 24 x 80 grid -> one-hot [N, k, 24, 80]."""
    s = F.interpolate(x, size=(24, 80), mode="area")
    n = len(s)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 24, device=x.device), torch.linspace(-1, 1, 80, device=x.device),
                            indexing="ij")
    f = torch.cat([s, xx.expand(n, 1, -1, -1), yy.expand(n, 1, -1, -1)], 1).flatten(2).transpose(1, 2)   # N P 5
    c = f[:, torch.linspace(0, f.shape[1] - 1, k, device=x.device).long()]
    for _ in range(iters):
        a = torch.cdist(f, c).argmin(2)
        oh = F.one_hot(a, k).float()
        c = (oh.transpose(1, 2) @ f) / oh.sum(1)[..., None].clamp_min(1)
    return F.one_hot(torch.cdist(f, c).argmin(2), k).float().transpose(1, 2).reshape(n, k, 24, 80)


def proj(i, o=256, h=1024):
    return nn.Sequential(nn.Linear(i, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Linear(h, o))


def boxes_in_view(theta, box):
    """source boxes [N, k, 4] (x1 y1 x2 y2, normalised) -> view boxes (sorted corners) and visible area fraction."""
    c = torch.stack([box[..., [0, 1]], box[..., [2, 3]]], 2).reshape(len(box), -1, 2)
    v = src_to_view(theta, c).reshape(len(box), -1, 2, 2)
    lo, hi = v.min(2).values, v.max(2).values
    vis = (hi.clamp(-1, 1) - lo.clamp(-1, 1)).clamp_min(0).prod(-1) / (hi - lo).prod(-1).clamp_min(1e-6)
    return torch.cat([lo.clamp(-1, 1), hi.clamp(-1, 1)], -1), vis


def to_roi(b, idx, fh, fw):
    """normalised view boxes [M, 4] -> roi_align boxes [M, 5] in feature-map pixels."""
    x1, y1 = (b[:, 0] + 1) / 2 * fw, (b[:, 1] + 1) / 2 * fh
    x2, y2 = (b[:, 2] + 1) / 2 * fw, (b[:, 3] + 1) / 2 * fh
    return torch.stack([idx.float(), x1, y1, x2, y2], 1)


class MultiMAE(nn.Module):
    def __init__(self, dim=192, depth=6, dec=128):
        super().__init__()
        self.vit = ViT(img=(H, W), patch=16, in_ch=3, dim=dim, depth=depth)       # RGB embedding + encoder
        self.embed_d = nn.Conv2d(2, dim, 16, 16)                                    # depth + validity channel
        self.mod = nn.Parameter(torch.zeros(2, 1, 1, dim))
        n = self.vit.n
        self.dec = nn.ModuleDict()
        for k, out in (("rgb", 16 * 16 * 3), ("depth", 16 * 16)):
            self.dec[k] = nn.ModuleDict(dict(
                inp=nn.Linear(dim, dec),
                xattn=nn.MultiheadAttention(dec, 4, batch_first=True),
                blk=nn.TransformerEncoderLayer(dec, 4, 4 * dec, 0.0, "gelu", batch_first=True, norm_first=True),
                out=nn.Linear(dec, out)))
        self.qpos = nn.Parameter(torch.randn(2, 1, n, dec) * 0.02)
        self.mtok = nn.Parameter(torch.zeros(2, 1, 1, dec))

    def forward(self, rgb, depth, keep_r, keep_d):
        v = self.vit
        tr = v.tokens(rgb) + v.pos[:, 1:] + self.mod[0]
        td = self.embed_d(depth).flatten(2).transpose(1, 2) + v.pos[:, 1:] + self.mod[1]
        g = lambda t, k: torch.gather(t, 1, k[..., None].expand(-1, -1, t.shape[2]))  # noqa: E731
        h = torch.cat([v.cls.expand(len(rgb), -1, -1) + v.pos[:, :1], g(tr, keep_r), g(td, keep_d)], 1)
        for b in v.blocks:
            h = b(h)
        h = v.norm(h)
        outs = []
        for i, (k, keep) in enumerate((("rgb", keep_r), ("depth", keep_d))):
            d = self.dec[k]
            mem = d["inp"](h)
            q = self.mtok[i].expand(len(rgb), v.n, -1).clone()
            own = mem[:, 1:1 + keep_r.shape[1]] if i == 0 else mem[:, 1 + keep_r.shape[1]:]
            q.scatter_(1, keep[..., None].expand(-1, -1, q.shape[2]), own)
            q = q + self.qpos[i]
            q = q + d["xattn"](q, mem, mem)[0]
            outs.append(d["out"](d["blk"](q)))
        return outs

    @torch.no_grad()
    def fmap(self, rgb):
        t = self.vit(rgb)[:, 1:]
        return t.transpose(1, 2).reshape(len(rgb), -1, self.vit.gh, self.vit.gw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--probe-steps", type=int, default=1500)
    ap.add_argument("--max-min", type=float, default=120)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = make_run(f"ssl_{a.model}", "SSL_A", "S-train", a.max_min)
    m = a.model
    try:
        z = np.load(DATA / "kstep.npz")
        if m == "multimae":
            zd = np.load(DATA / "kobj_rgbd.npz")
    except FileNotFoundError as e:
        return finish(run, "blocked", f"data: {e}", notes=NOTES[m])
    xtr_u8 = torch.from_numpy(z["x_train"]).to(dev)
    ytr = torch.from_numpy(z["y_train"].astype(np.int64)).to(dev)
    xva_u8 = torch.from_numpy(z["x_val"]).to(dev)
    yva = torch.from_numpy(z["y_val"].astype(np.int64)).to(dev)

    if m == "multimae":
        net = MultiMAE().to(dev)
        params = list(net.parameters())
        prgb = torch.from_numpy(zd["rgb"]).to(dev)
        pdep = torch.from_numpy(zd["depth"]).to(dev)                               # metres, 0 = no return
    else:
        net = ResNet(3, stride8=True).to(dev)
        tnet = copy.deepcopy(net)
        heads = nn.ModuleDict()
        if m == "pixpro":
            heads["p"] = nn.Sequential(nn.Conv2d(256, 1024, 1), nn.BatchNorm2d(1024), nn.ReLU(), nn.Conv2d(1024, 256, 1))
            heads["g"] = nn.Conv2d(256, 256, 1)
        else:
            heads["p"] = proj(256)
            heads["q"] = proj(256)
        heads = heads.to(dev)
        thead = copy.deepcopy(heads["p"])
        params = list(net.parameters()) + list(heads.parameters())
    ref_net = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(params, 1.5e-4 if m == "multimae" else 1e-3, weight_decay=0.05 if m == "multimae" else 1e-5)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 200))

    step = 0
    for step in range(a.steps):
        idx = torch.from_numpy(rng.choice(len(prgb if m == "multimae" else xtr_u8), a.bs, replace=False)).to(dev)
        if m == "multimae":
            rgb = to_x(prgb[idx])
            if rng.random() < 0.5:
                rgb, dep = rgb.flip(-1), pdep[idx].flip(-1)
            else:
                dep = pdep[idx]
            valid = (dep > 0).float()[:, None]
            dlog = torch.where(dep > 0, dep.clamp_min(1).log(), torch.zeros_like(dep))[:, None]
            n_tok = net.vit.n
            vis_total = n_tok * 2 // 4
            frac = float(rng.dirichlet([1.0, 1.0])[0])
            kr = int(np.clip(round(vis_total * frac), 1, n_tok - 1))
            kd = vis_total - kr
            kd = int(np.clip(kd, 1, n_tok - 1))
            keep_r = torch.rand(a.bs, n_tok, device=dev).argsort(1)[:, :kr]
            keep_d = torch.rand(a.bs, n_tok, device=dev).argsort(1)[:, :kd]
            out_r, out_d = net(rgb, torch.cat([dlog / 4, valid], 1), keep_r, keep_d)
            mr = torch.ones(a.bs, n_tok, dtype=torch.bool, device=dev).scatter_(1, keep_r, False)
            md = torch.ones(a.bs, n_tok, dtype=torch.bool, device=dev).scatter_(1, keep_d, False)
            pr = patchify(rgb, 16)
            pr = (pr - pr.mean(-1, keepdim=True)) / (pr.var(-1, keepdim=True) + 1e-6).sqrt()
            l_rgb = F.mse_loss(out_r[mr], pr[mr])
            pd, pv = patchify(dlog, 16), patchify(valid, 16)
            l_d = ((out_d - pd).abs() * pv)[md].sum() / pv[md].sum().clamp_min(1)
            loss = l_rgb + l_d
        else:
            x = to_x(xtr_u8[idx])
            th = view_pair(a.bs, dev)
            v = [jitter(warp(x, t, (H, VW))) for t in th]
            f = [net(vi) for vi in v]                                                  # N 256 12 20
            with torch.no_grad():
                tf = [tnet(vi) for vi in v]
            fh, fw = f[0].shape[-2:]
            if m == "pixpro":
                cc = [cell_coords(t, fh, fw) for t in th]
                pos = torch.cdist(cc[0], cc[1]) < 0.7 * 2 * th[0][:, 1, 1, None, None] / fh   # N P P
                loss = 0
                for i, j in ((0, 1), (1, 0)):
                    y = heads["p"](f[i])
                    yf = F.normalize(y.flatten(2), dim=1)                                  # N C P
                    sim = F.relu(torch.einsum("ncp,ncq->npq", yf, yf)) ** 2
                    gy = heads["g"](y).flatten(2)                                         # N C P
                    prop = F.normalize(torch.einsum("npq,ncq->ncp", sim, gy), dim=1)
                    with torch.no_grad():
                        tz = F.normalize(thead(tf[j]).flatten(2), dim=1)
                    cos = torch.einsum("ncp,ncq->npq", prop, tz)
                    pm = pos if i == 0 else pos.transpose(1, 2)
                    loss = loss - (cos * pm).sum() / pm.sum().clamp_min(1)
                loss = loss / 2
            elif m == "detcon":
                r = regions(x)
                w = [warp(r, t, (fh, fw), mode="bilinear") for t in th]                    # N K fh fw
                area = [wi.sum((2, 3)) for wi in w]
                ok = (area[0] > 2) & (area[1] > 2)                                          # >= 2 cells in both
                pool = lambda fm, wi: torch.einsum("nchw,nkhw->nkc", fm, wi) / wi.sum((2, 3))[..., None].clamp_min(1e-6)  # noqa
                loss = 0
                for i, j in ((0, 1), (1, 0)):
                    pq = heads["q"](heads["p"](pool(f[i], w[i])[ok]))
                    with torch.no_grad():
                        tz = thead(pool(tf[j], w[j])[ok])
                    loss = loss + byol_loss(pq, tz)
                loss = loss / 2
            else:                                                                           # soco, resim
                if m == "soco":
                    r = regions(x)
                    ys = torch.linspace(-1, 1, 24, device=dev)
                    xs = torch.linspace(-1, 1, 80, device=dev)
                    has = r.sum((2, 3)) > 30
                    col, row = r.amax(2) > 0, r.amax(3) > 0                                   # N K 80, N K 24
                    inf = torch.tensor(float("inf"), device=dev)
                    bx = torch.stack([torch.where(col, xs, inf).amin(-1), torch.where(row, ys, inf).amin(-1),
                                      torch.where(col, xs, -inf).amax(-1), torch.where(row, ys, -inf).amax(-1)], -1)
                    bx = torch.where(has[..., None], bx, torch.zeros_like(bx))
                else:                                                                       # resim window
                    lo = torch.maximum(*(t[:, :, 2] - t[:, :, :2].abs().sum(2) for t in th))
                    hi = torch.minimum(*(t[:, :, 2] + t[:, :, :2].abs().sum(2) for t in th))
                    size = (hi - lo).clamp_min(1e-3) * 0.5
                    start = lo + torch.rand_like(lo) * (hi - lo - size).clamp_min(0)
                    bx = torch.cat([start, start + size], 1)[:, None]                          # N 1 4
                    has = torch.ones(a.bs, 1, dtype=torch.bool, device=dev)
                vb = [boxes_in_view(t, bx) for t in th]
                ok = has & (vb[0][1] > 0.5) & (vb[1][1] > 0.5)
                n_i = torch.arange(a.bs, device=dev)[:, None].expand_as(ok)[ok]
                if ok.sum() < 4:
                    continue
                loss = 0
                for fo, ft in ((f, tf),):
                    rois = [to_roi(vb[k][0][ok], n_i, fh, fw) for k in range(2)]
                    ro = [roi_align(fo[k], rois[k], 3, 1.0, aligned=True).mean((2, 3)) for k in range(2)]
                    with torch.no_grad():
                        rt = [roi_align(ft[k], rois[k], 3, 1.0, aligned=True).mean((2, 3)) for k in range(2)]
                    for i, j in ((0, 1), (1, 0)):
                        q = heads["q"](heads["p"](ro[i]))
                        with torch.no_grad():
                            kk = thead(rt[j])
                        if m == "soco":
                            loss = loss + byol_loss(q, kk) / 2
                        else:
                            logits = F.normalize(q, dim=1) @ F.normalize(kk, dim=1).T / 0.2
                            loss = loss + F.cross_entropy(logits, torch.arange(len(q), device=dev)) / 2
                if m == "resim":                                                           # global term
                    gq = [heads["q"](heads["p"](fi.mean((2, 3)))) for fi in f]
                    with torch.no_grad():
                        gk = [thead(ti.mean((2, 3))) for ti in tf]
                    for i, j in ((0, 1), (1, 0)):
                        logits = F.normalize(gq[i], dim=1) @ F.normalize(gk[j], dim=1).T / 0.2
                        loss = loss + F.cross_entropy(logits, torch.arange(a.bs, device=dev)) / 2
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 3.0)
        opt.step()
        sched.step()
        if m != "multimae":
            ema(tnet, net, 0.99)
            ema(thead, heads["p"], 0.99)
        if step % 25 == 0:
            run.log(step, loss=loss.item())
        if run.out_of_time():
            run.log(step, stopped="time cap")
            break

    net.eval()
    if m == "multimae":
        fn, rfn, ch = net.fmap, ref_net.fmap, 192
    else:
        fn, rfn, ch = net, ref_net, 256
    with torch.no_grad():
        xtr, xva = to_x(xtr_u8), to_x(xva_u8)
    miou = seg_probe(fn, ch, xtr, ytr, xva, yva, dev, a.probe_steps)
    ref = seg_probe(rfn, ch, xtr, ytr, xva, yva, dev, a.probe_steps)
    conv = loss_decreased(run)
    ok = conv and miou > ref
    reason = "converged, probe above random-init" if ok else ("no loss decrease" if not conv else
                                                              "probe not above random-init")
    finish(run, "pass" if ok else "fail", reason, "seg-probe val mIoU (19 classes)", miou, ref,
           NOTES[m] + f"; pre-training {step + 1} steps x {a.bs}; probe {a.probe_steps} steps, "
           f"{len(xtr)} train / {len(xva)} val frames")


if __name__ == "__main__":
    main()

"""wsl_seg.py - weakly supervised segmentation, first-pass convergence check (S).

    python p3/wsl_seg.py --model affinitynet     # affinitynet irnet seam toco scribblesup | boxinst
KITTI-STEP 96 x 320 (data/kstep.npz). Weak labels derived from the ground truth (registry 14.10):
  image-level labels = classes covering >= 1 % of the valid pixels (affinitynet, irnet, seam, toco);
  scribbles = up to 3 horizontal strokes (<= 30 px) inside each class region eroded by 2 px (scribblesup).
Metric: val mIoU (19 classes) of the final segmentation network. Reference: predicting the most frequent training
class everywhere (Phase 1 segrt chance). Pass: training loss decreased and mIoU above the reference.
Multi-stage methods: (1) CAM classifier (ResNet-18 dense variant, 1x1 class maps, GAP, multi-label BCE), (2) the
method's refinement -> pseudo masks for the train frames (CAM < 0.3 after refinement = ignore), (3) a segmentation
network (semisl.SegNet) trained on the pseudo masks. The logged loss is stage (1) (+ stage-2 losses as extra
fields); ToCo is single-stage; ScribbleSup trains the segmentation network directly.
BoxInst: KITTI-MOTS instance crops (data/kmots_inst.npz, p3/prep_p3boxinst.py; car / pedestrian, 64 x 64 with 20 %
margin, sequences 0000-0015 train, 0016-0020 test), only the box as label. Metric: mean mask IoU on the test crops.
Reference: the filled box as the mask. Pass: loss decreased and IoU above the filled box.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import DATA, finish, loss_decreased, make_run, seed  # noqa: E402
from semisl import SegNet, seg_eval, to_x  # noqa: E402
from ssl_dense import regions  # noqa: E402
from sslkit import ResNet, ViT, miou  # noqa: E402

NOTES = {
    "affinitynet": "AffinityNet (Ahn & Kwak 2018): CAM seeds (> 0.5 confident, < 0.2 / between ignored), affinity "
                   "net (128-d features, a = exp(-L1)), pairs within radius 4 at 1/8 resolution, balanced loss, "
                   "random walk (beta 8, 8 iterations) of the CAM",
    "irnet": "IRNet (Ahn et al. 2019) reduced: class-boundary branch learned from the same seed pairs, affinity = "
             "1 - max boundary on the pair's path (sampled at 3 points), random walk as AffinityNet. Workshop: no "
             "displacement field / instance part",
    "seam": "SEAM (Wang et al. 2020): CAM equivariance between the frame and its 0.5x rescale (ER, L1), pixel "
            "correlation module (PCM) refining the CAM with feature affinities, ECR loss; pseudo masks from the PCM CAM",
    "toco": "ToCo (Ru et al. 2023) reduced: single-stage ViT (dim 192, depth 6, patch 8), CAM from patch tokens, "
            "patch-token contrast (PTC) on confident CAM tokens, online segmentation head trained on CAM pseudo "
            "labels after 1/4 of the steps. Workshop: no class-token contrast (CTC), no CRF",
    "scribblesup": "ScribbleSup (Lin et al. 2016) reduced: scribbles propagated to k-means colour-position regions "
                   "(32 per frame, standing in for superpixels) + partial cross entropy; 2 rounds (round 2 adds the "
                   "network's confident (> 0.7) predictions of the frame's scribbled classes)",
    "boxinst": "BoxInst (Tian et al. 2021) on box crops: small U-Net mask head, projection loss (dice of the x / y "
               "max-projections against the box) + pairwise colour-affinity loss (Lab similarity > 0.3, 8 "
               "neighbours at dilation 2). Workshop: crop-level mask head (paper: CondInst on full images)",
}
NC = 19


class CAMNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = ResNet(3, stride8=True)
        self.cls = nn.Conv2d(256, NC, 1, bias=False)

    def forward(self, x):
        f = self.enc(x)
        cam = self.cls(f)
        return F.adaptive_avg_pool2d(cam, 1).flatten(1), cam, f


def norm_cam(cam, labels):
    c = F.relu(cam) * labels[:, :, None, None]
    return c / c.flatten(2).max(2).values.clamp_min(1e-5)[:, :, None, None]


def pseudo_from_cam(cam, thr=0.3):
    v, a = cam.max(1)
    return torch.where(v < thr, torch.full_like(a, 255), a)


def neighbours(h, w, r, dev):
    """index pairs (i, j) of grid cells within radius r (j after i)."""
    off = [(dy, dx) for dy in range(0, r + 1) for dx in range(-r, r + 1)
           if (dy > 0 or dx > 0) and dy * dy + dx * dx <= r * r]
    ys, xs = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    I, J = [], []
    for dy, dx in off:
        y2, x2 = ys + dy, xs + dx
        ok = (y2 < h) & (x2 >= 0) & (x2 < w)
        I.append((ys * w + xs)[ok])
        J.append((y2 * w + x2)[ok])
    return torch.cat(I), torch.cat(J)


def random_walk(cam, aff_fn, I, J, h, w, beta=8, iters=8):
    """cam [N, C, h, w]; aff_fn(n) -> affinities [len(I)] for frame n."""
    out = []
    for n in range(len(cam)):
        a = aff_fn(n).clamp(1e-5, 1) ** beta
        A = torch.zeros(h * w, h * w, device=cam.device)
        A[I, J] = a
        A[J, I] = a
        A = A + torch.eye(h * w, device=cam.device)
        T = A / A.sum(1, keepdim=True)
        v = cam[n].flatten(1)
        for _ in range(iters):
            v = v @ T
        out.append(v.view(-1, h, w))
    return torch.stack(out)


def rgb2lab(x01):
    def f(t):
        return torch.where(t > 0.008856, t.clamp_min(1e-6) ** (1 / 3), 7.787 * t + 16 / 116)
    c = torch.where(x01 > 0.04045, ((x01 + 0.055) / 1.055) ** 2.4, x01 / 12.92)
    M = torch.tensor([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], device=x01.device)
    xyz = torch.einsum("ij,njhw->nihw", M, c) / torch.tensor([0.9505, 1.0, 1.089], device=x01.device)[None, :, None, None]
    fx, fy, fz = f(xyz[:, 0]), f(xyz[:, 1]), f(xyz[:, 2])
    return torch.stack([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], 1)


class UNetS(nn.Module):
    def __init__(self):
        super().__init__()
        cb = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(),  # noqa: E731
                                        nn.Conv2d(o, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU())
        self.e1, self.e2, self.e3 = cb(3, 32), cb(32, 64), cb(64, 128)
        self.u2, self.u1 = nn.ConvTranspose2d(128, 64, 2, 2), nn.ConvTranspose2d(64, 32, 2, 2)
        self.d2, self.d1 = cb(128, 64), cb(64, 32)
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        h1 = self.e1(x)
        h2 = self.e2(F.max_pool2d(h1, 2))
        h3 = self.e3(F.max_pool2d(h2, 2))
        d2 = self.d2(torch.cat([self.u2(h3), h2], 1))
        return self.out(self.d1(torch.cat([self.u1(d2), h1], 1)))


def boxinst(a, run, rng, dev):
    try:
        z = np.load(DATA / "kmots_inst.npz")
    except FileNotFoundError as e:
        return finish(run, "blocked", f"data: {e}", notes=NOTES["boxinst"])
    xtr = torch.from_numpy(z["x_tr"]).to(dev)
    btr = torch.from_numpy(z["b_tr"]).to(dev).float()
    xte, mte, bte = (torch.from_numpy(z[k]).to(dev) for k in ("x_te", "m_te", "b_te"))
    net = UNetS().to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    offs = [(dy, dx) for dy in (-2, 0, 2) for dx in (-2, 0, 2) if dy or dx]

    def dice(p, t):
        return 1 - (2 * (p * t).sum(1) + 1) / ((p * p).sum(1) + (t * t).sum(1) + 1)
    step = 0
    for step in range(a.steps):
        i = torch.from_numpy(rng.choice(len(xtr), a.bs)).to(dev)
        x01 = xtr[i].permute(0, 3, 1, 2).float() / 255
        b = btr[i][:, None]
        if rng.random() < 0.5:
            x01, b = x01.flip(-1), b.flip(-1)
        p = torch.sigmoid(net(x01 * 2 - 1))
        lproj = (dice(p.amax(2).flatten(1), b.amax(2).flatten(1)) + dice(p.amax(3).flatten(1), b.amax(3).flatten(1))).mean()
        lab = rgb2lab(x01)
        lp, cnt = 0, 0
        for dy, dx in offs:
            ln_ = torch.roll(lab, (dy, dx), (2, 3))
            pn = torch.roll(p, (dy, dx), (2, 3))
            sim = torch.exp(-(lab - ln_).norm(dim=1, keepdim=True) / 2)
            w = ((sim > 0.3) & (b > 0)).float()
            same = p * pn + (1 - p) * (1 - pn)
            lp = lp - (torch.log(same.clamp_min(1e-5)) * w).sum()
            cnt = cnt + w.sum()
        lpair = lp / cnt.clamp_min(1)
        loss = lproj + lpair
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25 == 0:
            run.log(step, loss=loss.item(), proj=lproj.item(), pair=lpair.item())
        if run.out_of_time():
            break
    net.eval()
    ious, ref = [], []
    with torch.no_grad():
        for j in range(0, len(xte), 256):
            x01 = xte[j:j + 256].permute(0, 3, 1, 2).float() / 255
            p = (torch.sigmoid(net(x01 * 2 - 1))[:, 0] > 0.5) & (bte[j:j + 256] > 0)
            g = mte[j:j + 256] > 0
            bb = bte[j:j + 256] > 0
            ious.append(((p & g).flatten(1).sum(1) / (p | g).flatten(1).sum(1).clamp_min(1)).float())
            ref.append(((bb & g).flatten(1).sum(1) / (bb | g).flatten(1).sum(1).clamp_min(1)).float())
    val, r = torch.cat(ious).mean().item(), torch.cat(ref).mean().item()
    conv = loss_decreased(run)
    ok = conv and val > r
    reason = "converged, mask IoU above the filled box" if ok else ("no loss decrease" if not conv else
                                                                    "mask IoU not above the filled box")
    return finish(run, "pass" if ok else "fail", reason, "test mask IoU", val, r,
                  NOTES["boxinst"] + f"; {len(xtr)} train / {len(xte)} test crops, {step + 1} steps")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-min", type=float, default=150)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = a.model
    run = make_run(f"wsl_{m}", "WSL_A", "S-train", a.max_min)
    if m == "boxinst":
        return boxinst(a, run, rng, dev)
    try:
        z = np.load(DATA / "kstep.npz")
    except FileNotFoundError as e:
        return finish(run, "blocked", f"data: {e}", notes=NOTES[m])
    xtr_u8 = torch.from_numpy(z["x_train"]).to(dev)
    ytr = torch.from_numpy(z["y_train"]).to(dev)                    # uint8 (memory: ~10k frames); long per batch
    xva, yva = to_x(torch.from_numpy(z["x_val"]).to(dev)), torch.from_numpy(z["y_val"].astype(np.int64)).to(dev)

    def onehot(y):                                                  # [n, H, W] uint8 -> [n, C, H, W] (void = 0)
        y = y.long()
        return F.one_hot(y.clamp(max=NC - 1), NC).permute(0, 3, 1, 2).float() * (y != 255)[:, None]
    labels, counts = [], torch.zeros(NC, device=dev)
    for j in range(0, len(ytr), 256):                               # image-level labels, chunked
        o = onehot(ytr[j:j + 256])
        nv = (ytr[j:j + 256] != 255).sum((1, 2)).clamp_min(1)
        labels.append((o.sum((2, 3)) / nv[:, None] >= 0.01).float())
        counts += o.sum((0, 2, 3))
    labels = torch.cat(labels)
    freq = counts.argmax()
    ref = miou(torch.full_like(yva[yva != 255], freq), yva[yva != 255])
    notes = NOTES[m]

    def frames(i):
        x, y, lb = to_x(xtr_u8[i]), ytr[i].long(), labels[i]
        f = torch.rand(len(i), device=dev) < 0.5
        return (torch.where(f[:, None, None, None], x.flip(-1), x), torch.where(f[:, None, None], y.flip(-1), y), lb)

    def train_seg(pseudo, steps, log_from=None):
        net = SegNet().to(dev)
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
        for k in range(steps):
            i = torch.from_numpy(rng.choice(len(xtr_u8), a.bs)).to(dev)
            x, pl = to_x(xtr_u8[i]), pseudo[i].long()
            if rng.random() < 0.5:
                x, pl = x.flip(-1), pl.flip(-1)
            loss = F.cross_entropy(net(x), pl, ignore_index=255)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if log_from is not None and k % 25 == 0:
                run.log(log_from + k, loss=loss.item())
        return net

    step = 0
    if m == "scribblesup":
        scrib = torch.full_like(ytr, 255)
        g = np.random.default_rng(777)
        sc = scrib.cpu().numpy()
        er_np = None
        for n in range(len(sc)):
            if n % 256 == 0:                                                               # erode by 2 px, chunked
                er_np = (-F.max_pool2d(-onehot(ytr[n:n + 256]), 5, 1, 2)).cpu().numpy() > 0.5
            e_n = er_np[n % 256]
            for c in range(NC):
                ys, xs = np.nonzero(e_n[c])
                if len(ys) == 0:
                    continue
                for _ in range(3):
                    k = g.integers(len(ys))
                    y0, x0 = ys[k], xs[k]
                    row = np.nonzero(e_n[c, y0])[0]
                    seg_ = row[(row >= x0) & (row < x0 + 30)]
                    sc[n, y0, seg_] = c
        scrib = torch.from_numpy(sc).to(dev)
        notes += f"; scribble pixels {float((scrib != 255).float().mean()):.4f} of all"
        pseudo = torch.full_like(ytr, 255)
        for j in range(0, len(xtr_u8), 64):                                               # region propagation
            x = to_x(xtr_u8[j:j + 64])
            r = regions(x, k=32)                                                           # N 32 24 80
            rr = F.interpolate(r, size=(96, 320), mode="nearest").argmax(1)                # N H W
            s_ = scrib[j:j + 64]
            for n in range(len(x)):
                lab_n = torch.full((32,), 255, dtype=torch.long, device=dev)
                has = s_[n] != 255
                if has.any():
                    for reg in rr[n][has].unique():
                        sel = has & (rr[n] == reg)
                        lab_n[reg] = s_[n][sel].long().mode().values
                pseudo[j + n] = torch.where(s_[n] != 255, s_[n], lab_n[rr[n]].to(s_.dtype))
        net = train_seg(pseudo, a.steps // 2, log_from=0)
        with torch.no_grad():                                                              # round 2
            net.eval()
            for j in range(0, len(xtr_u8), 32):
                pr = F.softmax(net(to_x(xtr_u8[j:j + 32])), 1)
                pr = pr * labels[j:j + 32][:, :, None, None]
                v, c = pr.max(1)
                cur = pseudo[j:j + 32]
                pseudo[j:j + 32] = torch.where((cur == 255) & (v > 0.7), c.to(cur.dtype), cur)
        net = train_seg(pseudo, a.steps // 2, log_from=a.steps // 2)
        step = a.steps - 1
        val = seg_eval([net], xva, yva)
    elif m == "toco":
        vit = ViT(img=(96, 320), patch=8, in_ch=3, dim=192, depth=6).to(dev)
        cls = nn.Linear(192, NC, bias=False).to(dev)
        seg = nn.Sequential(nn.Conv2d(192, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(), nn.Conv2d(128, NC, 1)).to(dev)
        params = list(vit.parameters()) + list(cls.parameters()) + list(seg.parameters())
        opt = torch.optim.AdamW(params, 2e-4, weight_decay=0.05)
        for step in range(a.steps):
            i = torch.from_numpy(rng.choice(len(xtr_u8), a.bs)).to(dev)
            x, _, lb = frames(i)
            t = vit(x)[:, 1:]                                                              # N 480 192
            cam = cls(t).transpose(1, 2).reshape(len(x), NC, 12, 40)
            lcls = F.binary_cross_entropy_with_logits(F.adaptive_avg_pool2d(cam, 1).flatten(1), lb)
            with torch.no_grad():
                nc = norm_cam(cam.detach(), lb)
                v, c = nc.max(1)
                tl = torch.where(v > 0.6, c, torch.where(v < 0.2, torch.full_like(c, -1), torch.full_like(c, -2)))
                tl = tl.flatten(1)
            tn = F.normalize(t, dim=2)
            sim = tn @ tn.transpose(1, 2)
            conf = tl >= 0
            same = (tl[:, :, None] == tl[:, None, :]) & conf[:, :, None] & conf[:, None, :]
            diff = (tl[:, :, None] != tl[:, None, :]) & conf[:, :, None] & conf[:, None, :]
            lptc = ((1 - sim) * same).sum() / same.sum().clamp_min(1) + (sim.clamp_min(0) * diff).sum() / \
                diff.sum().clamp_min(1)
            loss = lcls + 0.2 * lptc
            if step >= a.steps // 4:
                pl = pseudo_from_cam(F.interpolate(nc, size=(96, 320), mode="bilinear", align_corners=False))
                so = F.interpolate(seg(t.transpose(1, 2).reshape(len(x), 192, 12, 40)), size=(96, 320),
                                   mode="bilinear", align_corners=False)
                loss = loss + 0.1 * F.cross_entropy(so, pl, ignore_index=255)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 25 == 0:
                run.log(step, loss=lcls.item(), ptc=lptc.item(), total=loss.item())
            if run.out_of_time():
                break

        class Wrap(nn.Module):
            def forward(self, x):
                t = vit(x)[:, 1:]
                return F.interpolate(seg(t.transpose(1, 2).reshape(len(x), 192, 12, 40)), size=x.shape[-2:],
                                     mode="bilinear", align_corners=False)
        w = Wrap()
        vit.eval()
        seg.eval()
        val = seg_eval([w], xva, yva)
    else:                                                                                  # CAM-based, 3 stages
        net = CAMNet().to(dev)
        pcm_proj = nn.Conv2d(256, 64, 1).to(dev)
        params = list(net.parameters()) + (list(pcm_proj.parameters()) if m == "seam" else [])
        opt = torch.optim.AdamW(params, 1e-3, weight_decay=1e-4)

        def pcm(cam, f):
            e = F.normalize(pcm_proj(f).flatten(2), dim=1)                                 # N 64 P
            aff = F.relu(e.transpose(1, 2) @ e)
            aff = aff / aff.sum(1, keepdim=True).clamp_min(1e-5)
            return (cam.flatten(2) @ aff).view_as(cam)

        cam_steps = a.steps // 2
        for step in range(cam_steps):
            i = torch.from_numpy(rng.choice(len(xtr_u8), a.bs)).to(dev)
            x, _, lb = frames(i)
            logit, cam, f = net(x)
            loss = F.binary_cross_entropy_with_logits(logit, lb)
            extra = {}
            if m == "seam":
                xs = F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False)
                logit2, cam2, f2 = net(xs)
                loss = loss + F.binary_cross_entropy_with_logits(logit2, lb)
                c1 = norm_cam(cam, lb)
                c1d = F.interpolate(c1, size=cam2.shape[-2:], mode="bilinear", align_corners=False)
                c2 = norm_cam(cam2, lb)
                er = (c1d - c2).abs().mean()
                p1 = pcm(c1, f.detach())
                p2 = pcm(c2, f2.detach())
                ecr = (F.interpolate(p1, size=p2.shape[-2:], mode="bilinear", align_corners=False) - c2).abs().mean() + \
                    (p2 - c1d).abs().mean()
                loss = loss + er + ecr
                extra = dict(er=er.item(), ecr=ecr.item())
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 25 == 0:
                run.log(step, loss=loss.item(), **extra)
            if run.out_of_time():
                break
        net.eval()
        h, w = 12, 40
        I, J = neighbours(h, w, 4, dev)
        aff_net = None
        if m in ("affinitynet", "irnet"):
            aff_net = nn.ModuleDict(dict(enc=ResNet(3, stride8=True), head=nn.Conv2d(256, 128 if m == "affinitynet"
                                                                                     else 1, 1))).to(dev)
            ao = torch.optim.AdamW(aff_net.parameters(), 1e-3, weight_decay=1e-4)

            def pair_aff(x):
                o = aff_net["head"](aff_net["enc"](x)).flatten(2)                           # N C P
                if m == "affinitynet":
                    return torch.exp(-(o[:, :, I] - o[:, :, J]).abs().mean(1))
                b = torch.sigmoid(o[:, 0])                                                  # boundary
                yi, xi, yj, xj = I // w, I % w, J // w, J % w
                mid = ((yi + yj) // 2) * w + (xi + xj) // 2
                return 1 - torch.stack([b[:, I], b[:, mid], b[:, J]], 0).amax(0)

            for k in range(a.steps // 4):
                i = torch.from_numpy(rng.choice(len(xtr_u8), a.bs)).to(dev)
                x, _, lb = frames(i)
                with torch.no_grad():
                    nc = norm_cam(net(x)[1], lb)
                    v, c = nc.flatten(2).max(1)
                    seed_ = torch.where(v > 0.5, c, torch.full_like(c, -1))
                    si, sj = seed_[:, I], seed_[:, J]
                    ok_ = (si >= 0) & (sj >= 0)
                    pos, neg = ok_ & (si == sj), ok_ & (si != sj)
                aff = pair_aff(x).clamp(1e-5, 1 - 1e-5)
                la = -(torch.log(aff) * pos).sum() / pos.sum().clamp_min(1) - \
                    (torch.log(1 - aff) * neg).sum() / neg.sum().clamp_min(1)
                ao.zero_grad()
                la.backward()
                ao.step()
                if k % 25 == 0:
                    run.log(cam_steps + k, loss_aff=la.item())
            aff_net.eval()
        pseudo = []
        with torch.no_grad():
            for j in range(0, len(xtr_u8), 16):
                x = to_x(xtr_u8[j:j + 16])
                lb = labels[j:j + 16]
                _, cam, f = net(x)
                nc = norm_cam(cam, lb)
                if m == "seam":
                    nc = norm_cam(pcm(nc, f), lb)
                elif aff_net is not None:
                    a_ = pair_aff(x)
                    nc = norm_cam(random_walk(nc, lambda n: a_[n], I, J, h, w), lb)
                pseudo.append(pseudo_from_cam(F.interpolate(nc, size=(96, 320), mode="bilinear",
                                                            align_corners=False)).to(torch.uint8))
        pseudo = torch.cat(pseudo)
        ps, ys_ = pseudo[:500].long(), ytr[:500].long()                                    # quality on 500 frames
        pm = ps != 255
        pq = miou(ps[pm & (ys_ != 255)], ys_[pm & (ys_ != 255)])
        notes += f"; pseudo masks: {float(pm.float().mean()):.3f} of pixels labelled, mIoU on them {pq:.3f}"
        segnet = train_seg(pseudo, a.steps // 2)
        val = seg_eval([segnet], xva, yva)
    conv = loss_decreased(run)
    ok = conv and val > ref
    reason = "converged, mIoU above the most-frequent-class reference" if ok else \
        ("no loss decrease" if not conv else "mIoU not above the most-frequent-class reference")
    finish(run, "pass" if ok else "fail", reason, "val mIoU (19 classes)", val, ref,
           notes + f"; {len(xtr_u8)} train / {len(xva)} val frames, {step + 1} steps (first stage)")


if __name__ == "__main__":
    main()

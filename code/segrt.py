"""segrt.py - real-time semantic segmentation on KITTI-STEP (19 Cityscapes classes), first-pass check (S).

    python p1/segrt.py --model bisenetv2     # bisenetv2 | pidnet | ddrnet (Phase 1) | fastscnn | stdc (Phase 2)
Images: KITTI tracking image_02 (the KITTI-MOTS copy on the server), labels: KITTI-STEP panoptic maps
(R channel = semantic id, 255 = void), resized to 96 x 320. Split as given by the KITTI-STEP folders (train / val).
Metric: val mIoU over the 19 classes; chance = mIoU of predicting the most frequent training class everywhere.
Pass: loss decreased and mIoU > chance.
All five are compact Workshop re-implementations of each paper's structure at reduced width / depth ("lite"):
  bisenetv2  detail branch + semantic branch (stem, gather-and-expand) + bilateral guided aggregation (Yu 2021)
  pidnet     P (detail), I (context), D (boundary) branches, Pag / Bag fusion, boundary loss (Xu 2023)
  ddrnet     dual-resolution branches with bilateral fusion + DAPPM context module (Pan 2022)
  fastscnn   learning-to-downsample, global feature extractor (bottlenecks + PPM), feature fusion (Poudel 2019)
  stdc       STDC backbone (short-term dense concatenation) + attention refinement + feature fusion (Fan 2021)
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, Run, device, loss_decreased, seed_all  # noqa: E402

STEP = Path(os.environ.get("P1_STEP", "<data_root>/Physical_AI/datasets/kitti-step"))
IMG = Path(os.environ.get("P1_KMIMG", "<data_root>/OD_MOT/home/Physical_AI/datasets/KITTI_MOTS/training/image_02"))
H, W, NC = 96, 320, 19


def prep():
    out = {}
    for split in ("train", "val"):
        X, Y = [], []
        for p in sorted(STEP.rglob("*.png")):
            parts = p.parts
            if split not in parts:
                continue
            seq, frame = parts[-2], p.name
            im = IMG / seq / frame
            if not im.exists():
                continue
            X.append(np.asarray(Image.open(im).convert("RGB").resize((W, H), Image.BILINEAR)))
            Y.append(np.asarray(Image.open(p).convert("RGB").resize((W, H), Image.NEAREST))[:, :, 0])
        if not X:
            sys.exit(f"STOP: no {split} pairs (labels under {STEP}, images under {IMG})")
        out[f"x_{split}"], out[f"y_{split}"] = np.stack(X), np.stack(Y)
        print(split, len(X), "frames")
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / "kstep.npz", **out)
    print("PREP_KSTEP: OK")


def cbr(i, o, k=3, s=1, g=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


def head(i, nc=NC):
    return nn.Sequential(cbr(i, 64), nn.Conv2d(64, nc, 1))


class GE(nn.Module):                                   # BiSeNetV2 gather-and-expand layer
    def __init__(self, i, o, s):
        super().__init__()
        self.a = nn.Sequential(cbr(i, i), nn.Conv2d(i, i * 6, 3, s, 1, groups=i, bias=False), nn.BatchNorm2d(i * 6),
                               nn.Conv2d(i * 6, o, 1, bias=False), nn.BatchNorm2d(o))
        self.sc = nn.Identity() if (i == o and s == 1) else nn.Sequential(
            nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False), nn.BatchNorm2d(i), nn.Conv2d(i, o, 1, bias=False),
            nn.BatchNorm2d(o))

    def forward(self, x):
        return F.relu(self.a(x) + self.sc(x))


class BiSeNetV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.detail = nn.Sequential(cbr(3, 64, s=2), cbr(64, 64), cbr(64, 64, s=2), cbr(64, 64), cbr(64, 128, s=2),
                                    cbr(128, 128))                                     # 1/8
        self.stem = nn.Sequential(cbr(3, 16, s=2), cbr(16, 16, s=2))                    # 1/4
        self.sem = nn.Sequential(GE(16, 32, 2), GE(32, 32, 1), GE(32, 64, 2), GE(64, 64, 1), GE(64, 128, 2),
                                 GE(128, 128, 1))                                       # 1/32
        self.ce = cbr(128, 128, 1)
        self.d2s, self.s2d = cbr(128, 128), cbr(128, 128)
        self.head = head(128)

    def forward(self, x):
        d = self.detail(x)
        s = self.sem(self.stem(x))
        s = s + self.ce(F.adaptive_avg_pool2d(s, 1))
        s_up = F.interpolate(self.s2d(s), size=d.shape[-2:], mode="bilinear", align_corners=False)
        agg = d * torch.sigmoid(s_up) + F.interpolate(s * torch.sigmoid(F.adaptive_avg_pool2d(self.d2s(d), s.shape[-2:])),
                                                      size=d.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(agg), None


class Basic(nn.Module):
    def __init__(self, i, o, s=1):
        super().__init__()
        self.b = nn.Sequential(cbr(i, o, s=s), nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o))
        self.sc = nn.Identity() if (i == o and s == 1) else nn.Sequential(nn.Conv2d(i, o, 1, s, bias=False),
                                                                         nn.BatchNorm2d(o))

    def forward(self, x):
        return F.relu(self.b(x) + self.sc(x))


class DAPPM(nn.Module):
    def __init__(self, i, m, o):
        super().__init__()
        self.scales = nn.ModuleList([cbr(i, m, 1)] + [nn.Sequential(nn.AvgPool2d(k, s, k // 2), cbr(i, m, 1))
                                                      for k, s in ((5, 2), (9, 4), (17, 8))] +
                                    [nn.Sequential(nn.AdaptiveAvgPool2d(1), cbr(i, m, 1))])
        self.fuse = cbr(m * 5, o, 1)

    def forward(self, x):
        outs, prev = [], None
        for sc in self.scales:
            y = F.interpolate(sc(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
            y = y if prev is None else y + prev                  # hierarchical residual as in DAPPM
            outs.append(y)
            prev = y
        return self.fuse(torch.cat(outs, 1))


class DDRNet(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.stem = nn.Sequential(cbr(3, c, s=2), cbr(c, c, s=2), Basic(c, c), Basic(c, 2 * c, 2))     # 1/8
        self.h1, self.l1 = Basic(2 * c, 2 * c), Basic(2 * c, 4 * c, 2)                                  # 1/8, 1/16
        self.l2h1, self.h2l1 = nn.Sequential(nn.Conv2d(4 * c, 2 * c, 1, bias=False), nn.BatchNorm2d(2 * c)), \
            nn.Sequential(nn.Conv2d(2 * c, 4 * c, 3, 2, 1, bias=False), nn.BatchNorm2d(4 * c))
        self.h2, self.l2 = Basic(2 * c, 2 * c), Basic(4 * c, 8 * c, 2)                                  # 1/8, 1/32
        self.l2h2 = nn.Sequential(nn.Conv2d(8 * c, 2 * c, 1, bias=False), nn.BatchNorm2d(2 * c))
        self.dappm = DAPPM(8 * c, 64, 2 * c)
        self.head = head(2 * c)

    def forward(self, x):
        x = self.stem(x)
        h, l = self.h1(x), self.l1(x)
        h, l = F.relu(h + F.interpolate(self.l2h1(l), size=h.shape[-2:], mode="bilinear", align_corners=False)), \
            F.relu(l + self.h2l1(h))
        h, l = self.h2(h), self.l2(l)
        h = F.relu(h + F.interpolate(self.l2h2(l), size=h.shape[-2:], mode="bilinear", align_corners=False))
        ctx = F.interpolate(self.dappm(l), size=h.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(h + ctx), None


class PIDNet(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.stem = nn.Sequential(cbr(3, c, s=2), cbr(c, c, s=2), Basic(c, 2 * c, 2))                   # 1/8
        self.i1, self.i2 = Basic(2 * c, 4 * c, 2), Basic(4 * c, 8 * c, 2)                                # I: 1/16, 1/32
        self.p1, self.p2 = Basic(2 * c, 2 * c), Basic(2 * c, 2 * c)                                      # P: 1/8
        self.d1, self.d2 = Basic(2 * c, c), Basic(c, c)                                                  # D: 1/8
        self.pag1 = nn.Conv2d(4 * c, 2 * c, 1)
        self.pag2 = nn.Conv2d(8 * c, 2 * c, 1)
        self.dctx = nn.Conv2d(8 * c, c, 1)
        self.ppm = DAPPM(8 * c, 32, 2 * c)
        self.bag_p, self.bag_i = cbr(2 * c, 2 * c), cbr(2 * c, 2 * c)
        self.bd = nn.Conv2d(c, 1, 1)
        self.head = head(2 * c)

    def forward(self, x):
        x = self.stem(x)
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        i1 = self.i1(x)
        p = self.p1(x)
        sig = torch.sigmoid((p * up(self.pag1(i1), p)).sum(1, keepdim=True))       # Pag: pixel attention guided
        p = (1 - sig) * p + sig * up(self.pag1(i1), p)
        d = self.d1(x)
        i2 = self.i2(i1)
        p = self.p2(p)
        sig = torch.sigmoid((p * up(self.pag2(i2), p)).sum(1, keepdim=True))
        p = (1 - sig) * p + sig * up(self.pag2(i2), p)
        d = self.d2(d + up(self.dctx(i2), d))
        ctx = up(self.ppm(i2), p)
        b = torch.sigmoid(self.bd(d))                                               # Bag: boundary-attention guided
        fused = self.bag_p(b * p) + self.bag_i((1 - b) * ctx)
        return self.head(fused), self.bd(d)


class Bottleneck(nn.Module):
    def __init__(self, i, o, s, t=6):
        super().__init__()
        self.use = s == 1 and i == o
        self.b = nn.Sequential(cbr(i, i * t, 1), cbr(i * t, i * t, 3, s, g=i * t),
                               nn.Conv2d(i * t, o, 1, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        return x + self.b(x) if self.use else self.b(x)


class FastSCNN(nn.Module):
    def __init__(self):
        super().__init__()
        dsc = lambda i, o, s: nn.Sequential(cbr(i, i, 3, s, g=i), cbr(i, o, 1))
        self.ltd = nn.Sequential(cbr(3, 32, s=2), dsc(32, 48, 2), dsc(48, 64, 2))                       # 1/8
        self.gfe = nn.Sequential(Bottleneck(64, 64, 2), Bottleneck(64, 64, 1), Bottleneck(64, 96, 2),
                                 Bottleneck(96, 96, 1), Bottleneck(96, 128, 1), Bottleneck(128, 128, 1))  # 1/32
        self.ppm = DAPPM(128, 32, 128)
        self.low = nn.Sequential(nn.Conv2d(64, 128, 1, bias=False), nn.BatchNorm2d(128))
        self.high = nn.Sequential(nn.Conv2d(128, 128, 3, 1, 1, groups=128, bias=False), nn.BatchNorm2d(128),
                                  nn.Conv2d(128, 128, 1, bias=False), nn.BatchNorm2d(128))
        self.head = head(128)

    def forward(self, x):
        lo = self.ltd(x)
        hi = F.interpolate(self.ppm(self.gfe(lo)), size=lo.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(F.relu(self.low(lo) + self.high(hi))), None


class STDCBlock(nn.Module):
    def __init__(self, i, o, s):
        super().__init__()
        self.c1 = cbr(i, o // 2, 1)
        self.c2 = cbr(o // 2, o // 4, 3, s)
        self.c3 = cbr(o // 4, o // 8)
        self.c4 = cbr(o // 8, o // 8)
        self.pool = nn.AvgPool2d(3, 2, 1) if s == 2 else nn.Identity()

    def forward(self, x):
        a = self.c1(x)
        b = self.c2(a)
        c = self.c3(b)
        d = self.c4(c)
        return torch.cat([self.pool(a), b, c, d], 1)


class STDC(nn.Module):
    def __init__(self):
        super().__init__()
        self.s12 = nn.Sequential(cbr(3, 32, s=2), cbr(32, 64, s=2))                                     # 1/4
        self.s3 = nn.Sequential(STDCBlock(64, 128, 2), STDCBlock(128, 128, 1))                          # 1/8
        self.s4 = nn.Sequential(STDCBlock(128, 256, 2), STDCBlock(256, 256, 1))                         # 1/16
        self.s5 = nn.Sequential(STDCBlock(256, 512, 2), STDCBlock(512, 512, 1))                         # 1/32
        self.arm4, self.arm5 = cbr(256, 128, 1), cbr(512, 128, 1)
        self.att4 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(128, 128, 1), nn.Sigmoid())
        self.att5 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(128, 128, 1), nn.Sigmoid())
        self.ffm = cbr(256, 128, 1)
        self.detail = nn.Conv2d(128, 1, 1)
        self.head = head(128)

    def forward(self, x):
        f3 = self.s3(self.s12(x))
        f4 = self.s4(f3)
        f5 = self.s5(f4)
        a5 = self.arm5(f5)
        a5 = a5 * self.att5(a5)
        a4 = self.arm4(f4)
        a4 = a4 * self.att4(a4) + F.interpolate(a5, size=f4.shape[-2:], mode="bilinear", align_corners=False)
        a4 = F.interpolate(a4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        sp = F.interpolate(self.arm4(f4), size=f3.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.ffm(torch.cat([a4, sp], 1))), self.detail(f3[:, :128])


def boundary(y):                                         # semantic edges as boundary / detail target
    k = torch.ones(1, 1, 3, 3, device=y.device)
    yf = y.float()[:, None]
    mx = F.max_pool2d(yf, 3, 1, 1)
    mn = -F.max_pool2d(-yf, 3, 1, 1)
    return ((mx - mn) > 0).float() * (F.conv2d(torch.ones_like(yf), k, padding=1) > 0).float()


def miou(pred, y):
    conf = torch.bincount((y[y != 255] * NC + pred[y != 255]).flatten(), minlength=NC * NC).view(NC, NC).double()
    iou = conf.diag() / (conf.sum(0) + conf.sum(1) - conf.diag()).clamp_min(1)
    present = (conf.sum(1) > 0)
    return float(iou[present].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--model", choices=["bisenetv2", "pidnet", "ddrnet", "fastscnn", "stdc"])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-min", type=float, default=90)
    a = ap.parse_args()
    if a.prep:
        return prep()
    seed_all()
    dev = device()
    z = np.load(DATA / "kstep.npz")
    t = lambda x: torch.from_numpy(x).to(dev)
    xtr, ytr, xte, yte = t(z["x_train"]), t(z["y_train"]).long(), t(z["x_val"]), t(z["y_val"]).long()
    for yy in (ytr, yte):
        yy[yy >= NC] = 255
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    norm = lambda x: (x.permute(0, 3, 1, 2).float() / 255 - mean) / std
    net = {"bisenetv2": BiSeNetV2, "pidnet": PIDNet, "ddrnet": DDRNet, "fastscnn": FastSCNN, "stdc": STDC}[a.model]()
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps, pct_start=0.05)
    run = Run(f"seg_{a.model}", "SEG", "S-train", a.max_min)
    for step in range(1, a.steps + 1):
        j = torch.randint(0, len(xtr), (a.bs,), device=dev)
        x, y = norm(xtr[j]), ytr[j]
        if torch.rand(1).item() < 0.5:
            x, y = x.flip(-1), y.flip(-1)
        logit, aux = net(x)
        logit = F.interpolate(logit, size=y.shape[-2:], mode="bilinear", align_corners=False)
        loss = F.cross_entropy(logit, y, ignore_index=255)
        if aux is not None:
            aux = F.interpolate(aux, size=y.shape[-2:], mode="bilinear", align_corners=False)
            loss = loss + 0.5 * F.binary_cross_entropy_with_logits(aux, boundary(y))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 25 == 0:
            run.log(step, loss=loss.item())
        if run.out_of_time():
            break
    net.eval()
    with torch.no_grad():
        preds = torch.cat([F.interpolate(net(norm(xte[i:i + 32]))[0], size=(H, W), mode="bilinear",
                                         align_corners=False).argmax(1) for i in range(0, len(xte), 32)])
    v = miou(preds, yte)
    major = int(torch.bincount(ytr[ytr != 255], minlength=NC).argmax())
    chance = miou(torch.full_like(yte, major), yte)
    conv = loss_decreased(run)
    ok = conv and v > chance
    run.finish("pass" if ok else "fail", "converged, mIoU above chance" if ok else
               ("loss did not decrease" if not conv else "mIoU not above chance"), "val mIoU", v, chance,
               f"{H}x{W}, {len(xtr)} train / {len(xte)} val frames; steps {step}; lite re-implementation")


if __name__ == "__main__":
    main()

"""semisl.py - semi-supervised classification and segmentation (Phase 3 SemiSL A), first-pass check (S).

    python p3/semisl.py --model comatch   # comatch simmatch noisy_student ups openmatch | cps u2pl unimatch
                                          # unimatch_v2 augseg stpp
Classification: Crop36 (36 classes), a fixed 10 % of the train crops labelled (split seed 777, the same for every
model and seed), the other 90 % unlabelled; metric = test top-1. OpenMatch (open-set): the 10 Fashion classes are
known (10 % of their crops labelled), the letter crops stay in the unlabelled set as outliers; metric = top-1 on the
Fashion test crops (+ outlier AUROC in notes).
Segmentation: KITTI-STEP 96 x 320 (data/kstep.npz), a fixed 10 % of the train frames labelled; metric = val mIoU
(19 classes). Network: ResNet-18 dense variant (sslkit, 1/8 resolution) + 3x3 / 1x1 head, bilinear upsampling.
Reference: the same network trained in the same job on the labelled part only, same steps and weak augmentation.
Pass: training loss decreased and the metric above that supervised-only reference.
Compact Workshop implementations of each method's core; deviations in NOTES / result.json.
"""
import argparse
import copy
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import DATA, auroc, common, finish, loss_decreased, make_run, seed  # noqa: E402
from sslkit import ResNet, ema, miou, rand_theta, warp  # noqa: E402

NOTES = {
    "comatch": "CoMatch (Li et al. 2021): FixMatch (tau 0.95) + 64-d embedding head, memory-smoothed pseudo-labels "
               "(alpha 0.9, queue 2560), pseudo-label graph (threshold 0.8) supervising the embedding graph "
               "(contrastive weight 1, temperature 0.2)",
    "simmatch": "SimMatch (Zheng et al. 2022): FixMatch + instance similarity to a labelled memory bank (EMA "
                "embeddings, temperature 0.1); the weak-view similarity, calibrated by the class pseudo-label "
                "(label unfolding), supervises the strong view (KL, weight 1). Workshop: no label aggregation step",
    "noisy_student": "Noisy Student (Xie et al. 2020): teacher on the labelled crops, soft pseudo-labels for the "
                     "unlabelled crops, student (same size; paper: equal or larger) with strong augmentation + "
                     "dropout 0.3 on labelled + pseudo-labelled data; 2 rounds (student becomes teacher). The S loss "
                     "rule is applied to the final student only (12-22 fix: earlier versions mixed the teacher and "
                     "student objectives in one curve)",
    "ups": "UPS (Rizve et al. 2021): MC-dropout (10 passes) uncertainty-aware selection of positive (p > 0.7, "
           "std < 0.05) and negative (p < 0.05, std < 0.005) pseudo-labels, negative-learning loss; 3 rounds, model "
           "re-initialised each round as in the paper",
    "openmatch": "OpenMatch (Saito et al. 2021): FixMatch + one-vs-all outlier heads (OVA loss with hard negative), "
                 "soft open-set consistency (SOCR, weight 0.5) on unlabelled data, FixMatch only on unlabelled "
                 "crops the OVA heads call inliers",
    "cps": "CPS (Chen et al. 2021): two networks with different initialisation supervise each other with hard "
           "pseudo-labels (weight 1.5); prediction = mean of both",
    "u2pl": "U2PL (Wang et al. 2022) reduced: EMA teacher, CE on reliable pixels (lowest 80 % entropy), contrastive "
            "loss pulling reliable pixel embeddings to their class prototype with unreliable pixels whose "
            "candidate classes exclude it as negatives (temperature 0.5); CutMix strong view",
    "unimatch": "UniMatch (Yang et al. 2023): FixMatch for segmentation (tau 0.95) with two strong image views "
                "(colour jitter, blur, CutMix) + a feature-perturbation stream (dropout 0.5 on encoder features)",
    "unimatch_v2": "UniMatch V2 (Yang et al. 2025) reduced: EMA teacher pseudo-labels, one strong image view, two "
                   "streams with complementary channel dropout on encoder features. Workshop: ResNet-18 "
                   "(paper: DINOv2 ViT)",
    "augseg": "AugSeg (Zhao et al. 2023): EMA teacher, random intensity augmentations with sampled strengths, "
              "adaptive CutMix whose probability follows the unlabelled image's confidence",
    "stpp": "ST++ (Yang et al. 2022): supervised teacher with strong augmentation, image-level reliability = mean "
            "IoU between the final and earlier (1/3, 2/3) checkpoint predictions, re-train on labelled + the "
            "reliable half first, then on all pseudo-labelled frames",
}
CLS = ("comatch", "simmatch", "noisy_student", "ups", "openmatch")


# ------------------------------------------------------------------ augmentations
def weak_img(x):
    th = rand_theta(len(x), x.device, (0.85, 1.0), flip=False)
    return warp(x, th, x.shape[-2:])


def strong_img(x):
    n, dev = len(x), x.device
    th = rand_theta(n, dev, (0.7, 1.0), flip=False)
    ang = (torch.rand(n, device=dev) - 0.5) * math.radians(40)
    rot = torch.stack([torch.stack([ang.cos(), -ang.sin()], 1), torch.stack([ang.sin(), ang.cos()], 1)], 1)
    th[:, :, :2] = rot @ th[:, :, :2]
    x = warp(x, th, x.shape[-2:])
    c = 1 + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.8
    b = (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.6
    x = ((x - x.mean((1, 2, 3), keepdim=True)) * c + x.mean((1, 2, 3), keepdim=True) + b)
    x = x + torch.randn_like(x) * 0.1 * torch.rand(n, 1, 1, 1, device=dev)
    for i in range(n):                                                     # random erasing (cutout 16-32 px)
        s = int(torch.randint(16, 33, (1,)))
        y0, x0 = int(torch.randint(0, x.shape[2] - s + 1, (1,))), int(torch.randint(0, x.shape[3] - s + 1, (1,)))
        x[i, :, y0:y0 + s, x0:x0 + s] = 0
    return x.clamp(-1, 1)


def colour_strong(x, strength=None):
    """segmentation strong view (geometry unchanged): brightness / contrast / saturation, grayscale, blur."""
    n, dev = len(x), x.device
    k = torch.rand(n, 1, 1, 1, device=dev) if strength is None else strength
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * (1 + (torch.rand_like(k) - 0.5) * 0.8 * k) + m + (torch.rand_like(k) - 0.5) * 0.6 * k
    g = x.mean(1, keepdim=True)
    x = g + (x - g) * (1 + (torch.rand_like(k) - 0.5) * 1.0 * k)
    gray = torch.rand(n, 1, 1, 1, device=dev) < 0.2
    x = torch.where(gray, x.mean(1, keepdim=True).expand_as(x), x)
    blur = torch.rand(n, 1, 1, 1, device=dev) < 0.5
    kk = torch.tensor([1., 4, 6, 4, 1], device=dev)
    kk = (kk[:, None] * kk[None]) / 256
    xb = F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), kk.view(1, 1, 5, 5).repeat(3, 1, 1, 1), groups=3)
    return torch.where(blur, xb, x).clamp(-1, 1)


def cutmix_box(n, h, w, dev, p=0.5):
    m = torch.zeros(n, 1, h, w, device=dev)
    for i in range(n):
        if torch.rand(1).item() < p:
            area = torch.empty(1).uniform_(0.02, 0.4).item() * h * w
            r = math.exp(torch.empty(1).uniform_(math.log(0.3), math.log(3.3)).item())
            bh, bw = min(h, int(math.sqrt(area * r))), min(w, int(math.sqrt(area / r)))
            y0, x0 = int(torch.randint(0, h - bh + 1, (1,))), int(torch.randint(0, w - bw + 1, (1,)))
            m[i, :, y0:y0 + bh, x0:x0 + bw] = 1
    return m


# ------------------------------------------------------------------ networks
class ClsNet(nn.Module):
    def __init__(self, n_cls, emb=64, p_drop=0.0, ova=False):
        super().__init__()
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),  # noqa: E731
                                       nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(c(1, 32), c(32, 64), c(64, 128), c(128, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.drop = nn.Dropout(p_drop)
        self.head = nn.Linear(128, n_cls)
        self.emb = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, emb))
        self.ova = nn.Linear(128, 2 * n_cls) if ova else None

    def forward(self, x, mc=False):
        h = self.f(x)
        h = F.dropout(h, self.drop.p, training=True) if mc else self.drop(h)
        return self.head(h), F.normalize(self.emb(h), dim=1), (self.ova(h) if self.ova is not None else None)


class SegNet(nn.Module):
    def __init__(self, nc=19):
        super().__init__()
        self.enc = ResNet(3, stride8=True)
        self.head = nn.Sequential(nn.Conv2d(256, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(), nn.Conv2d(128, nc, 1))
        self.proj = nn.Conv2d(256, 64, 1)

    def forward(self, x, feat_drop=None, emb=False):
        f = self.enc(x)
        if feat_drop is not None:
            f = f * feat_drop
        out = F.interpolate(self.head(f), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return (out, F.normalize(self.proj(f), dim=1)) if emb else out


# ------------------------------------------------------------------ helpers
def acc_of(net, x, y):
    net.eval()
    with torch.no_grad():
        p = torch.cat([net(x[i:i + 1024])[0].argmax(1) for i in range(0, len(x), 1024)])
    net.train()
    return (p == y).float().mean().item()


def seg_eval(nets, x, y):
    for n_ in nets:
        n_.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x), 16):
            preds.append(sum(F.softmax(n_(x[i:i + 16]), 1) for n_ in nets).argmax(1))
    for n_ in nets:
        n_.train()
    p = torch.cat(preds)
    v = y != 255
    return miou(p[v], y[v])


def to_x(u8):
    return u8.permute(0, 3, 1, 2).float().div(127.5).sub(1)


def supervised_cls(xl, yl, n_cls, steps, bs, dev, rng):
    net = ClsNet(n_cls).to(dev)
    opt = torch.optim.SGD(net.parameters(), 0.03, momentum=0.9, nesterov=True, weight_decay=5e-4)
    for _ in range(steps):
        i = torch.from_numpy(rng.choice(len(xl), bs)).to(dev)
        loss = F.cross_entropy(net(weak_img(xl[i]))[0], yl[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def supervised_seg(xl, yl, steps, bs, dev, rng, run=None, strong=False):
    net = SegNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    snaps = []
    for step in range(steps):
        i = torch.from_numpy(rng.choice(len(xl), bs)).to(dev)
        x, y = to_x(xl[i]), yl[i]
        if rng.random() < 0.5:
            x, y = x.flip(-1), y.flip(-1)
        if strong:
            x = colour_strong(x)
        loss = F.cross_entropy(net(x), y, ignore_index=255)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if run is not None and step % 25 == 0:
            run.log(step, loss=loss.item())
        if step + 1 in (steps // 3, 2 * steps // 3):
            snaps.append(copy.deepcopy(net).eval())
    return net, snaps


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--mu", type=int, default=4, help="unlabelled / labelled batch ratio (classification)")
    ap.add_argument("--max-min", type=float, default=120)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = make_run(f"semi_{a.model}", "SEMISL_A", "S-train", a.max_min)
    m = a.model
    split = np.random.default_rng(777)                                    # fixed labelled split
    if m in CLS:
        data, meta = common.load_crops(dev)
        xtr, ytr = data["train"]
        xte, yte = data["test"]
        n_cls = 36
        if m == "openmatch":
            known = torch.tensor([meta["classes"].index(c) for c in meta["normal_classes"]], device=dev)
            remap = torch.full((36,), -1, dtype=torch.long, device=dev)
            remap[known] = torch.arange(len(known), device=dev)
            kn = torch.isin(ytr, known)
            idx_k = np.where(kn.cpu().numpy())[0]
            lab = split.choice(idx_k, len(idx_k) // 10, replace=False)
            xl, yl = xtr[lab], remap[ytr[lab]]
            unl = np.setdiff1d(np.arange(len(xtr)), lab)
            xu = xtr[unl]
            tk = torch.isin(yte, known)
            xte_k, yte_k = xte[tk], remap[yte[tk]]
            n_cls = len(known)
        else:
            lab = split.choice(len(xtr), len(xtr) // 10, replace=False)
            xl, yl = xtr[lab], ytr[lab]
            xu = xtr[np.setdiff1d(np.arange(len(xtr)), lab)]
        ref_net = supervised_cls(xl, yl, n_cls, a.steps, a.bs, dev, np.random.default_rng(s + 1))
        ref = acc_of(ref_net, xte_k, yte_k) if m == "openmatch" else acc_of(ref_net, xte, yte)
        del ref_net
    else:
        try:
            z = np.load(DATA / "kstep.npz")
        except FileNotFoundError as e:
            return finish(run, "blocked", f"data: {e}", notes=NOTES[m])
        xall = torch.from_numpy(z["x_train"]).to(dev)
        yall = torch.from_numpy(z["y_train"].astype(np.int64)).to(dev)
        xva, yva = to_x(torch.from_numpy(z["x_val"]).to(dev)), torch.from_numpy(z["y_val"].astype(np.int64)).to(dev)
        lab = split.choice(len(xall), max(2, len(xall) // 10), replace=False)
        xl, yl = xall[lab], yall[lab]
        xu = xall[np.setdiff1d(np.arange(len(xall)), lab)]
        bs = max(2, a.bs // 8)
        ref_net, _ = supervised_seg(xl, yl, a.steps, bs, dev, np.random.default_rng(s + 1))
        ref = seg_eval([ref_net], xva, yva)
        del ref_net
    notes = NOTES[m]
    step = 0

    # ============================================================== classification
    if m in CLS:
        def lab_batch():
            i = torch.from_numpy(rng.choice(len(xl), a.bs)).to(dev)
            return xl[i], yl[i]

        def unl_batch(k):
            i = torch.from_numpy(rng.choice(len(xu), k)).to(dev)
            return xu[i], i

        if m in ("comatch", "simmatch", "openmatch"):
            net = ClsNet(n_cls, ova=m == "openmatch").to(dev)
            opt = torch.optim.SGD(net.parameters(), 0.03, momentum=0.9, nesterov=True, weight_decay=5e-4)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: math.cos(7 * math.pi * i / (16 * a.steps)))
            qlen = 2560
            q_emb = F.normalize(torch.randn(qlen, 64, device=dev), dim=1)
            q_prob = torch.full((qlen, n_cls), 1.0 / n_cls, device=dev)
            bank = F.normalize(torch.randn(len(xl), 64, device=dev), dim=1)          # SimMatch labelled bank
            ptr = 0
            for step in range(a.steps):
                x_l, y_l = lab_batch()
                x_u, _ = unl_batch(a.bs * a.mu)
                xw, xs = weak_img(x_u), strong_img(x_u)
                lo, eo, oo = net(torch.cat([weak_img(x_l), xw, xs]))
                nl = len(x_l)
                lo_l, lo_w, lo_s = lo[:nl], lo[nl:nl + len(x_u)], lo[nl + len(x_u):]
                e_w, e_s = eo[nl:nl + len(x_u)], eo[nl + len(x_u):]
                loss = F.cross_entropy(lo_l, y_l)
                with torch.no_grad():
                    p_w = F.softmax(lo_w, 1)
                if m == "comatch":
                    with torch.no_grad():
                        sim = torch.exp(e_w @ q_emb.T / 0.1)
                        sim = sim / sim.sum(1, keepdim=True)
                        p_w = 0.9 * p_w + 0.1 * sim @ q_prob
                        conf, pl = p_w.max(1)
                        Q = (p_w @ p_w.T >= 0.8).float()
                        Q.fill_diagonal_(1)
                        Q = Q / Q.sum(1, keepdim=True)
                        q_emb[ptr:ptr + len(e_w)] = e_w.detach()[: qlen - ptr]
                        q_prob[ptr:ptr + len(e_w)] = p_w[: qlen - ptr]
                        ptr = (ptr + len(e_w)) % qlen
                    lu = (F.cross_entropy(lo_s, pl, reduction="none") * (conf >= 0.95).float()).mean()
                    logits = torch.exp(e_s @ e_w.detach().T / 0.2)
                    lc = -(Q * torch.log(logits / logits.sum(1, keepdim=True) + 1e-7)).sum(1).mean()
                    loss = loss + lu + lc
                elif m == "simmatch":
                    with torch.no_grad():
                        li = torch.from_numpy(rng.choice(len(xl), a.bs)).to(dev)
                        bank[li] = F.normalize(0.7 * bank[li] + 0.3 * F.normalize(net(xl[li])[1], dim=1), dim=1)
                        qi = F.softmax(e_w @ bank.T / 0.1, 1)                              # instance pseudo-label
                        oh = F.one_hot(yl, n_cls).float()
                        qi = qi * (p_w @ oh.T)                                             # unfolding: calibrate
                        qi = qi / qi.sum(1, keepdim=True).clamp_min(1e-8)
                        conf, pl = p_w.max(1)
                    lu = (F.cross_entropy(lo_s, pl, reduction="none") * (conf >= 0.95).float()).mean()
                    ps = F.log_softmax(e_s @ bank.T / 0.1, 1)
                    loss = loss + lu + F.kl_div(ps, qi, reduction="batchmean")
                else:                                                                      # openmatch
                    def ova_loss(o, y):
                        o = F.softmax(o.view(len(o), 2, -1), 1)
                        pos = -torch.log(o[:, 1, :].gather(1, y[:, None]) + 1e-8).mean()
                        neg_mask = torch.ones_like(o[:, 0, :]).scatter_(1, y[:, None], 0)
                        neg = (-torch.log(o[:, 0, :] + 1e-8) * neg_mask).max(1).values.mean()
                        return pos + neg
                    o_l, o_w, o_s = oo[:nl], oo[nl:nl + len(x_u)], oo[nl + len(x_u):]
                    loss = loss + ova_loss(o_l, y_l)
                    pw, ps_ = F.softmax(o_w.view(len(o_w), 2, -1), 1), F.softmax(o_s.view(len(o_s), 2, -1), 1)
                    loss = loss + 0.5 * ((pw - ps_) ** 2).sum((1, 2)).mean()               # SOCR
                    with torch.no_grad():
                        inlier = pw[:, 1, :].gather(1, p_w.argmax(1)[:, None])[:, 0] > 0.5
                        conf, pl = p_w.max(1)
                    lu = (F.cross_entropy(lo_s, pl, reduction="none") * ((conf >= 0.95) & inlier).float()).mean()
                    loss = loss + lu
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                if step % 25 == 0:
                    run.log(step, loss=loss.item())
                if run.out_of_time():
                    break
            if m == "openmatch":
                val = acc_of(net, xte_k, yte_k)
                net.eval()
                with torch.no_grad():
                    o = torch.cat([net(xte[i:i + 1024])[2] for i in range(0, len(xte), 1024)])
                    pr = torch.cat([net(xte[i:i + 1024])[0] for i in range(0, len(xte), 1024)]).argmax(1)
                    osc = 1 - F.softmax(o.view(len(o), 2, -1), 1)[:, 1, :].gather(1, pr[:, None])[:, 0]
                notes += f"; outlier AUROC (letters vs Fashion test) {auroc(osc.cpu().numpy(), (~tk).long().cpu().numpy()):.3f}"
            else:
                val = acc_of(net, xte, yte)
        else:                                                                              # noisy_student, ups
            rounds = 2 if m == "noisy_student" else 3
            per = a.steps // (rounds + (1 if m == "noisy_student" else 0))
            gstep = 0
            teacher = None
            if m == "noisy_student":
                teacher = ClsNet(n_cls).to(dev)
                opt = torch.optim.SGD(teacher.parameters(), 0.03, momentum=0.9, nesterov=True, weight_decay=5e-4)
                for _ in range(per):
                    x_l, y_l = lab_batch()
                    loss = F.cross_entropy(teacher(weak_img(x_l))[0], y_l)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    if gstep % 25 == 0:
                        run.log(gstep, loss_pre=loss.item())                       # teacher stage
                    gstep += 1
            pos_idx = neg = None
            for r in range(rounds):
                if m == "noisy_student":
                    teacher.eval()
                    with torch.no_grad():
                        soft = torch.cat([F.softmax(teacher(xu[i:i + 1024])[0], 1) for i in range(0, len(xu), 1024)])
                    net = ClsNet(n_cls, p_drop=0.3).to(dev)
                elif r > 0:
                    net.eval()
                    with torch.no_grad():
                        ps = torch.stack([torch.cat([F.softmax(net(xu[i:i + 1024], mc=True)[0], 1)
                                                     for i in range(0, len(xu), 1024)]) for _ in range(10)])
                    mu_, sd_ = ps.mean(0), ps.std(0)
                    conf, plab = mu_.max(1)
                    pos_idx = torch.where((conf > 0.7) & (sd_.gather(1, plab[:, None])[:, 0] < 0.05))[0]
                    pos_lab = plab[pos_idx]
                    neg = ((mu_ < 0.05) & (sd_ < 0.005)).float()
                    net = ClsNet(n_cls, p_drop=0.3).to(dev)                                # re-initialise
                else:
                    net = ClsNet(n_cls, p_drop=0.3).to(dev)
                opt = torch.optim.SGD(net.parameters(), 0.03, momentum=0.9, nesterov=True, weight_decay=5e-4)
                for _ in range(per):
                    x_l, y_l = lab_batch()
                    loss = F.cross_entropy(net(strong_img(x_l) if m == "noisy_student" else weak_img(x_l))[0], y_l)
                    if m == "noisy_student":
                        x_u, iu = unl_batch(a.bs * 2)
                        loss = loss - (soft[iu] * F.log_softmax(net(strong_img(x_u))[0], 1)).sum(1).mean()
                    elif pos_idx is not None and len(pos_idx) > 0:
                        j = torch.from_numpy(rng.choice(len(pos_idx), a.bs)).to(dev)
                        loss = loss + F.cross_entropy(net(weak_img(xu[pos_idx[j]]))[0], pos_lab[j])
                        k = torch.from_numpy(rng.choice(len(xu), a.bs)).to(dev)
                        pn = F.softmax(net(weak_img(xu[k]))[0], 1)
                        nm = neg[k]
                        loss = loss + (-(torch.log(1 - pn + 1e-7) * nm).sum(1) / nm.sum(1).clamp_min(1)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    if gstep % 25 == 0:                                            # S rule on the final model
                        key = "loss" if (m != "noisy_student" or r == rounds - 1) else "loss_pre"
                        run.log(gstep, **{key: loss.item()}, round=r)
                    gstep += 1
                    if run.out_of_time():
                        break
                teacher = net
            step = gstep - 1
            val = acc_of(net, xte, yte)
            if m == "ups" and pos_idx is not None:
                notes += f"; last round {len(pos_idx)} positive pseudo-labels of {len(xu)}"
        metric = "test top-1 (10 Fashion classes)" if m == "openmatch" else "test top-1 (36 classes)"

    # ============================================================== segmentation
    else:
        def lb():
            i = torch.from_numpy(rng.choice(len(xl), bs)).to(dev)
            x, y = to_x(xl[i]), yl[i]
            f = torch.rand(len(x), device=dev) < 0.5
            return torch.where(f[:, None, None, None], x.flip(-1), x), torch.where(f[:, None, None], y.flip(-1), y)

        def ub(k=bs):
            i = torch.from_numpy(rng.choice(len(xu), k)).to(dev)
            x = to_x(xu[i])
            f = torch.rand(len(x), device=dev) < 0.5
            return torch.where(f[:, None, None, None], x.flip(-1), x)

        if m == "stpp":
            teacher, snaps = supervised_seg(xl, yl, a.steps // 3, bs, dev, rng, run=run, strong=True)
            with torch.no_grad():
                pls, rel = [], []
                for i in range(0, len(xu), 16):
                    x = to_x(xu[i:i + 16])
                    p = teacher(x).argmax(1)
                    pls.append(p)
                    for k in range(len(x)):
                        rel.append(np.mean([miou(sn(x[k:k + 1]).argmax(1), p[k:k + 1]) for sn in snaps]))
                pl_all = torch.cat(pls)
            order = np.argsort(-np.array(rel))
            reliable = order[: len(order) // 2]
            gstep = a.steps // 3
            net = None
            for stage, pool in ((0, reliable), (1, order)):
                net = SegNet().to(dev)
                opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
                for _ in range(a.steps // 3):
                    x, y = lb()
                    j = torch.from_numpy(rng.choice(pool, bs)).to(dev)
                    xu_, yu_ = colour_strong(to_x(xu[j])), pl_all[j]
                    loss = F.cross_entropy(net(torch.cat([x, xu_])), torch.cat([y, yu_]), ignore_index=255)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    if gstep % 25 == 0:
                        run.log(gstep, loss=loss.item(), stage=stage + 1)
                    gstep += 1
                if stage == 0:
                    with torch.no_grad():
                        pl_all = torch.cat([net(to_x(xu[i:i + 16])).argmax(1) for i in range(0, len(xu), 16)])
            step = gstep - 1
            val = seg_eval([net], xva, yva)
            notes += f"; reliable half of {len(order)} unlabelled frames (mean stability IoU " \
                     f"{np.mean([rel[i] for i in reliable]):.3f})"
        else:
            nets = [SegNet().to(dev)] + ([SegNet().to(dev)] if m == "cps" else [])
            params = [p for n_ in nets for p in n_.parameters()]
            opt = torch.optim.AdamW(params, 1e-3, weight_decay=1e-4)
            teacher = copy.deepcopy(nets[0]) if m in ("u2pl", "unimatch_v2", "augseg") else None
            for step in range(a.steps):
                x, y = lb()
                xw = ub()
                n = len(xw)
                loss = sum(F.cross_entropy(n_(x), y, ignore_index=255) for n_ in nets)
                if m == "cps":
                    o1, o2 = nets[0](xw), nets[1](xw)
                    loss = loss + 1.5 * (F.cross_entropy(o1, o2.argmax(1).detach()) +
                                         F.cross_entropy(o2, o1.argmax(1).detach()))
                else:
                    src = teacher if teacher is not None else nets[0]
                    with torch.no_grad():
                        src.eval()
                        pw = F.softmax(src(xw), 1)
                        src.train()
                        conf, pl = pw.max(1)
                    if m in ("unimatch", "augseg", "u2pl"):                               # CutMix between unl.
                        perm = torch.randperm(n, device=dev)
                        if m == "augseg":
                            p_mix = conf.mean((1, 2))                                         # adaptive probability
                            box = cutmix_box(n, *xw.shape[-2:], dev, p=1.0) * \
                                (torch.rand(n, device=dev) < p_mix)[:, None, None, None].float()
                        else:
                            box = cutmix_box(n, *xw.shape[-2:], dev)
                        mix = lambda t: t * (1 - box[:, 0]) + t[perm] * box[:, 0] if t.dim() == 3 else \
                            t * (1 - box) + t[perm] * box                                     # noqa: E731
                        strength = torch.rand(n, 1, 1, 1, device=dev) if m == "augseg" else None
                        xs = colour_strong(mix(xw), strength)
                        pl_s, conf_s = mix(pl.float()).long(), mix(conf)
                    else:
                        xs, pl_s, conf_s = colour_strong(xw), pl, conf
                    if m == "unimatch":
                        xs2 = colour_strong(xw)
                        f = nets[0].enc(xw)
                        o_fp = F.interpolate(nets[0].head(F.dropout2d(f, 0.5)), size=xw.shape[-2:], mode="bilinear",
                                             align_corners=False)
                        w = (conf >= 0.95).float()
                        l1 = (F.cross_entropy(nets[0](xs), pl_s, reduction="none") * (conf_s >= 0.95).float()).mean()
                        l2 = (F.cross_entropy(nets[0](xs2), pl, reduction="none") * w).mean()
                        lfp = (F.cross_entropy(o_fp, pl, reduction="none") * w).mean()
                        loss = loss + 0.25 * (l1 + l2) + 0.5 * lfp
                    elif m == "unimatch_v2":
                        f = nets[0].enc(xs)
                        keep = (torch.rand(n, f.shape[1], 1, 1, device=dev) < 0.5).float()
                        w = (conf >= 0.95).float()
                        for dm in (keep * 2, (1 - keep) * 2):                                # complementary dropout
                            o = F.interpolate(nets[0].head(f * dm), size=xw.shape[-2:], mode="bilinear",
                                              align_corners=False)
                            loss = loss + 0.5 * (F.cross_entropy(o, pl, reduction="none") * w).mean()
                    elif m == "augseg":
                        loss = loss + (F.cross_entropy(nets[0](xs), pl_s, reduction="none") *
                                       (conf_s >= 0.95).float()).mean()
                    else:                                                                    # u2pl
                        out, e = nets[0](xs, emb=True)
                        ent = -(pw * pw.clamp_min(1e-8).log()).sum(1)
                        ent_s = (ent * (1 - box[:, 0]) + ent[perm] * box[:, 0])
                        thr = torch.quantile(ent_s.flatten()[::97], 0.8)
                        rel = ent_s <= thr
                        loss = loss + (F.cross_entropy(out, pl_s, reduction="none") * rel.float()).mean()
                        _, el = nets[0](x, emb=True)                                          # labelled embeddings
                        yd = F.interpolate(y[:, None].float(), size=el.shape[-2:], mode="nearest")[:, 0].long()
                        ev = el.permute(0, 2, 3, 1)[yd != 255]
                        cv = yd[yd != 255]
                        protos = torch.zeros(19, 64, device=dev).index_add_(0, cv, ev.detach())
                        protos = F.normalize(protos, dim=1)
                        rd = F.interpolate(rel[:, None].float(), size=e.shape[-2:], mode="nearest")[:, 0] > 0
                        pd_ = F.interpolate(pl_s[:, None].float(), size=e.shape[-2:], mode="nearest")[:, 0].long()
                        anc, alab = e.permute(0, 2, 3, 1)[rd], pd_[rd]
                        negs = e.permute(0, 2, 3, 1)[~rd].detach()
                        if len(anc) > 0 and len(negs) > 0:
                            k = torch.randperm(len(anc), device=dev)[:256]
                            kn = torch.randperm(len(negs), device=dev)[:256]
                            pos = (anc[k] * protos[alab[k]]).sum(1, keepdim=True) / 0.5
                            ng = anc[k] @ negs[kn].T / 0.5
                            loss = loss + F.cross_entropy(torch.cat([pos, ng], 1),
                                                          torch.zeros(len(k), dtype=torch.long, device=dev))
                opt.zero_grad()
                loss.backward()
                opt.step()
                if teacher is not None:
                    ema(teacher, nets[0], 0.99)
                if step % 25 == 0:
                    run.log(step, loss=loss.item())
                if run.out_of_time():
                    break
            val = seg_eval(nets, xva, yva)
        metric = "val mIoU (19 classes)"
        notes += f"; {len(xl)} labelled / {len(xu)} unlabelled frames"
    conv = loss_decreased(run)
    ok = conv and val > ref
    reason = "converged, above the supervised-only reference" if ok else \
        ("no loss decrease" if not conv else "not above the supervised-only reference")
    finish(run, "pass" if ok else "fail", reason, metric, val, ref, notes + f"; {step + 1} steps")


if __name__ == "__main__":
    main()

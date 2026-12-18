"""Controlled follow-up using the 2026-12-17 frozen Qwen features. No training-time access to holdout scores."""

from pathlib import Path
import sys, os, copy, math, time, hashlib, json, random, argparse

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent))
from train import Inputs, Forecast, setseed, statehash
from train import write, read, jsonl, device, sha, load_tensor, saved, P, KEYS
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np

os.chdir(P)
R = D / "results"
SEEDS = [42, 43, 44]
# weak text, temporal transformer, feature difference, visual auxiliary, DIS, history
CFG = {
    "M0": (0, 0, 0, 0, 0, 1),
    "M": (1, 0, 0, 0, 0, 1),
    "N": (1, 1, 0, 0, 0, 1),
    "P": (1, 1, 1, 0, 0, 1),
    "Q": (1, 1, 1, 1, 0, 1),
    "R": (1, 1, 1, 1, 1, 1),
    "R0": (0, 1, 1, 1, 1, 1),
    "RV": (0, 1, 1, 1, 1, 0),
}
B = 16


class NewBank(Inputs):
    def __init__(self):
        super().__init__()
        self.flow = {}
        for variant in ["flow", "reverse"]:
            x = np.load(D / "data" / (variant + ".npz"), allow_pickle=False)
            assert list(x["tokens"]) == [r["token"] for r in self.rows]
            assert np.isfinite(x["features"]).all()
            self.flow[variant] = torch.tensor(x["features"], device="cuda")
        # Target for the auxiliary head. This tensor is never passed to its forward method.
        self.ego_targets = torch.stack(
            (self.hist[:, 10], self.hist[:, 3] / self.hist[:, 2]), dim=-1
        )

    def features(self, ids, flags, variant="normal", donor=None):
        txt, tem, diff, aux, use_flow, history = flags
        q = torch.as_tensor(ids, dtype=torch.long, device="cuda")
        pic = torch.as_tensor(donor, dtype=torch.long, device="cuda") if donor is not None else q
        x = self.bank[pic]
        dt = self.T[pic, 1:] - self.T[pic, :2]
        flow = self.flow["flow"][pic] if use_flow else None
        if variant == "reverse":
            x = x.flip(1)
            dt = dt.flip(1)
            if use_flow:
                flow = self.flow["reverse"][pic]
        elif variant == "repeat":
            x = x[:, 2:3].expand(-1, 3, -1, -1)
            if use_flow:
                flow = torch.zeros_like(flow)
        word = None
        if txt and variant != "none":
            idx = (
                self.actions[q] if variant not in KEYS else torch.full_like(q, KEYS.index(variant))
            )
            word = self.words[idx]
        return x, dt, self.hist[q] if history else None, word, flow


class MotionNet(Forecast):
    def __init__(self, tag):
        super().__init__()
        self.flags = CFG[tag]
        txt, tem, diff, aux, flow, history = self.flags
        # Start with exactly the two original rows of the common prediction layer.
        h = self.head

        def branch(k):
            layer = nn.Linear(256, 1)
            with torch.no_grad():
                layer.weight.copy_(h.coord_head[-1].weight[k : k + 1])
                layer.bias.copy_(h.coord_head[-1].bias[k : k + 1])
            return nn.Sequential(copy.deepcopy(h.coord_head[0]), nn.GELU(), layer)

        self.forward_head = branch(0)
        self.lateral_head = branch(1)
        h.coord_head = nn.Identity()
        self.gate = nn.Linear(512, 2)
        nn.init.zeros_(self.gate.weight)
        with torch.no_grad():
            self.gate.bias.copy_(torch.tensor([-3.0, 1.5]))
        if not txt:
            self.gate.requires_grad_(False)
            self.word.requires_grad_(False)
        if not history:
            self.hist.requires_grad_(False)
        if tem:
            self.down = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 128))
            self.time = nn.Parameter(0.02 * torch.randn(1, 3, 1, 128))
            self.temporal = nn.TransformerEncoderLayer(
                128, 4, 256, dropout=0.1, batch_first=True, norm_first=True, activation="gelu"
            )
            self.up = nn.Linear(128, 512, bias=False)
            self.visual_query = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 512, bias=False))
            self.visual_state = nn.Sequential(
                nn.LayerNorm(256), nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 2)
            )
            if not aux:
                self.visual_state.requires_grad_(False)
        if diff:
            self.rate = nn.Linear(128, 128, bias=False)
        if flow:
            self.flow_proj = nn.Sequential(nn.Linear(12, 128), nn.GELU(), nn.Linear(128, 128))

    def forward(self, features, dt, history, word, flow):
        txt, tem, diff, aux, use_flow, use_hist = self.flags
        h = self.head
        b = len(features)
        source = h.memory_proj(features.float())
        q = h.traj_tokens.expand(b, -1, -1)
        motion_hat = None
        if tem:
            # The visual path precedes the history and text branches.
            z = self.down(source)
            if diff:
                rates = (z[:, 1:] - z[:, :-1]) * (0.5 / dt[:, :, None, None])
                z = z + torch.cat([torch.zeros_like(z[:, :1]), self.rate(rates)], dim=1) * 0.5
            if use_flow:
                z = z + torch.cat([torch.zeros_like(z[:, :1]), self.flow_proj(flow)], dim=1)
            z = (z + self.time).transpose(1, 2).reshape(b * 72, 3, 128)
            z = self.temporal(z).reshape(b, 72, 3, 128).transpose(1, 2)
            source = source + 0.25 * self.up(z)
            pooled = z.mean(2)
            visual = torch.cat([pooled[:, 2], pooled[:, 2] - pooled[:, 0]], -1)
            if aux:
                motion_hat = self.visual_state(visual)
            q = q + 0.05 * self.visual_query(visual).unsqueeze(1)
        mem = (source + self.timecode).reshape(b, 216, 512)
        if use_hist:
            q = q + 0.1 * self.hist(history).unsqueeze(1)
        state = h.norm(h.decoder(tgt=q, memory=mem))
        g = None
        if word is not None:
            g = torch.sigmoid(self.gate(state))
            offset = self.word(word).unsqueeze(1)
            sx = state + 0.20 * g[:, :, 0:1] * offset
            sy = state + 0.20 * g[:, :, 1:2] * offset
        else:
            sx = sy = state
        return torch.cat([self.forward_head(sx), self.lateral_head(sy)], dim=-1), motion_hat, g


@torch.no_grad()
def infer(net, db, idx, variant="normal", donors=None):
    net.eval()
    pred = []
    ah = []
    gg = []
    for i in range(0, len(idx), B):
        ii = idx[i : i + B]
        a, b, g = net(
            *db.features(ii, net.flags, variant, donors[i : i + B] if donors is not None else None)
        )
        pred.append(a)
        if b is not None:
            ah.append(b)
        if g is not None:
            gg.append(g)
    return torch.cat(pred), torch.cat(ah) if ah else None, torch.cat(gg) if gg else None


def fit(db, seed, tag):
    out = R / f"{tag}_{seed}"
    if (out / "done.json").exists():
        assert read(out / "done.json")["sha"] == sha(out / "best.pt")
        return
    out.mkdir(exist_ok=False, parents=True)
    t = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    tr = db.indices("train")
    val = db.indices("dev")
    assert len(tr) == 1000 and len(val) == 200
    setseed(seed)
    net = MotionNet(tag).cuda()
    netcfg = dict(
        seed=seed,
        group=tag,
        flags=net.flags,
        init=statehash(net),
        split=sha("locked.jsonl"),
        trainer=sha(D / "motion.py"),
        lr=1e-4,
        wd=0.01,
        rounds=10,
        batch=B,
        aux_weight=0.25,
        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
    )
    write(out / "config.json", netcfg)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
    rng = random.Random(seed)
    best = math.inf
    hist = []
    for ep in range(1, 11):
        order = tr.copy()
        rng.shuffle(order)
        net.train()
        a1 = 0
        a2 = 0
        for pos in range(0, len(order), B):
            ix = order[pos : pos + B]
            opt.zero_grad(set_to_none=True)
            pred, m, g = net(*db.features(ix, net.flags))
            main = F.smooth_l1_loss(pred, db.gt[ix])
            extra = F.smooth_l1_loss(m, db.ego_targets[ix]) if m is not None else main.detach() * 0
            (main + 0.25 * extra).backward()
            if ep == 1 and pos == 0:
                grads = {
                    k: float(p.grad.norm()) for k, p in net.named_parameters() if p.grad is not None
                }
                keys = ["forward_head.2.weight", "lateral_head.2.weight"]
                for on, k in zip(
                    net.flags,
                    [
                        "gate.weight",
                        "temporal.self_attn.in_proj_weight",
                        "rate.weight",
                        "visual_state.3.weight",
                        "flow_proj.0.weight",
                        "hist.weight",
                    ],
                ):
                    if on:
                        keys.append(k)
                assert all(grads[k] > 0 for k in keys), keys
                write(out / "gradients.json", grads)
            nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            a1 += main.detach() * len(ix)
            a2 += extra.detach() * len(ix)
        a, _, _ = infer(net, db, val)
        e = torch.linalg.vector_norm(a - db.gt[val], dim=-1)
        s = dict(ade=float(e.mean()), fde=float(e[:, -1].mean()))
        hist.append(dict(round=ep, loss=float(a1 / 1000), aux=float(a2 / 1000), dev=s))
        jsonl(out / "curve.jsonl", hist)
        if s["ade"] < best:
            best = s["ade"]
            saved(out, net, netcfg, ep, s)
        print(tag, seed, ep, "dev", s, flush=True)
    ck = load_tensor(out / "best.pt")
    net.load_state_dict(ck["state"], strict=True)
    a, _, _ = infer(net, db, val)
    assert abs(float(torch.linalg.vector_norm(a - db.gt[val], dim=-1).mean()) - best) < 1e-5
    meta = dict(
        best=ck["epoch"],
        sha=sha(out / "best.pt"),
        seconds=time.perf_counter() - t,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    write(out / "done.json", meta)
    print("TRAINED", tag, seed, meta["best"], round(meta["seconds"], 1), flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    db = NewBank()
    for seed in SEEDS:
        for tag in CFG:
            fit(db, seed, tag)
    print("ALL_TRAINED", flush=True)

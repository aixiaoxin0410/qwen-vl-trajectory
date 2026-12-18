"""Predeclared, matched-budget trainer. Holdout ground truth is only scored in evaluate.py."""

from pathlib import Path
import json, random, math, time, hashlib, os, sys
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from extract import P, records, triplet, read, sha
from trajectory_model import TrajectoryQueryHead


def motioninfo(meta):
    state = []
    for h in meta["history"]:
        assert h["timestamp_us"] < meta["timestamp"] and h["dt"] < 0
        state.extend([h["x"] / 10, h["y"] / 3, h["dt"], h["yaw"] / 30, 1.0])
    prev = meta["history"][0]
    vx, vy = prev["x"] / prev["dt"], prev["y"] / prev["dt"]
    state.extend([vx / 10, vy / 3])
    return state, [vx, vy]


os.chdir(P)
SEEDS = [42, 43, 44]
# n train, number of true images, past ego motion, weak instruction
GROUPS = {
    "J250": (250, 1, True, False),
    "J500": (500, 1, True, False),
    "J": (1000, 1, True, False),
    "I": (1000, 0, True, False),
    "K": (1000, 3, True, False),
    "L": (1000, 3, True, True),
    "V": (1000, 1, False, False),
    "W": (1000, 3, False, False),
}
KEYS = ["straight", "left", "right"]
BATCH = 16
LR = 1.0e-4
ROUNDS = 10


def write(file, x):
    file = Path(file)
    t = file.with_suffix(".part")
    t.write_text(json.dumps(x, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    t.replace(file)


def jsonl(file, rows):
    Path(file).write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def setseed(n):
    torch.manual_seed(n)
    torch.cuda.manual_seed_all(n)
    random.seed(n)
    np.random.seed(n)


def statehash(m):
    return hashlib.sha256(
        b"".join(x.detach().cpu().contiguous().numpy().tobytes() for x in m.state_dict().values())
    ).hexdigest()


def history(r):
    return motioninfo(
        {
            "timestamp": r["ts"],
            "history": [
                dict(**h, timestamp_us=int(round(r["ts"] + h["dt"] * 1e6))) for h in r["hist"]
            ],
        }
    )[0]


def device():
    return torch.device("cuda")


def load_tensor(p):
    return torch.load(p, map_location="cpu", weights_only=True)


class Inputs:
    def __init__(self):
        start = time.monotonic()
        self.rows = records()
        assert read("lock_stats.json")["sha256"] == sha("locked.jsonl")
        assert len(self.rows) == 1500 and len({r["token"] for r in self.rows}) == len(self.rows)
        self.splits = {
            s: [i for i, r in enumerate(self.rows) if r["split"] == s]
            for s in ["train", "dev", "holdout"]
        }
        for a, sa in self.splits.items():
            for b, sb in self.splits.items():
                if a != b:
                    for attr in ("log", "scene", "token"):
                        assert not (
                            {self.rows[i][attr] for i in sa} & {self.rows[i][attr] for i in sb}
                        )
        ids = [t for r in self.rows for t in triplet(r)]
        assert len(ids) == len(set(ids)) == 4500
        self.bank = torch.empty((len(ids), 72, 2048), dtype=torch.bfloat16, device=device())
        for off in range(0, len(ids), 90):
            pt = load_tensor(f"cache/block_{off:04d}.pt")
            assert (
                pt["max_tokens"] == 768
                and pt["tokens"] == ids[off : off + 90]
                and pt["features"].shape == (90, 72, 2048)
            )
            assert torch.isfinite(pt["features"]).all()
            self.bank[off : off + 90].copy_(pt["features"])
        self.bank = self.bank.view(-1, 3, 72, 2048)
        self.words = load_tensor("cache/text.pt").cuda().float()
        self.actions = torch.tensor([KEYS.index(r["action"]) for r in self.rows], device=device())
        self.hist = torch.tensor(
            [history(r) for r in self.rows], dtype=torch.float32, device=device()
        )
        self.gt = torch.tensor([r["gt"] for r in self.rows], device=device(), dtype=torch.float32)
        self.T = torch.tensor(
            [[r["hist"][1]["dt"], r["hist"][0]["dt"], 0.0] for r in self.rows],
            dtype=torch.float32,
            device=device(),
        )
        print("READY", self.bank.shape, "seconds %.1f" % (time.monotonic() - start), flush=True)

    def indices(self, split, n=1000):
        return [i for i in self.splits[split] if self.rows[i]["stage"] <= n]

    def get(self, indices, nframe, history_on, text_on, pics=None, prompt=None):
        b = len(indices)
        ids = torch.as_tensor(indices, dtype=torch.long, device=device())
        if nframe == 0:
            features = None
        elif nframe == 1:
            features = self.bank[ids, 2:3]
        else:
            assert nframe == 3
            features = self.bank[ids if pics is None else torch.as_tensor(pics, device=device())]
        if nframe == 1 and pics is not None:
            features = self.bank[torch.as_tensor(pics, device=device()), 2:3]
        motion = self.hist[ids] if history_on else None
        text = None
        if text_on and prompt != "none":
            labs = (
                self.actions[ids]
                if prompt is None
                else torch.full((b,), KEYS.index(prompt), dtype=torch.long, device=device())
            )
            text = self.words[labs]
        return features, motion, text, b


class Forecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = TrajectoryQueryHead(2048)
        self.hist = nn.Linear(12, 512, bias=False)
        self.word = nn.Linear(2048, 512, bias=False)
        self.timecode = nn.Parameter(torch.randn(1, 3, 1, 512) * 0.02)

    def forward(self, features, motion, word, b):
        h = self.head
        q = h.traj_tokens.expand(b, -1, -1)
        if motion is not None:
            q = q + 0.1 * self.hist(motion).unsqueeze(1)
        if word is not None:
            q = q + 0.1 * self.word(word).unsqueeze(1)
        assert q.shape == (b, 6, 512)
        # Shared backbone. Leave the decoder layout identical across all comparisons.
        # No previous pixels are present in single-image trials.
        if features is None:
            z = q.new_zeros(b, 1, 1, 2048)
        else:
            z = features.float()
        mem = h.memory_proj(z)
        mem = (mem + self.timecode).expand(-1, 3, 72, -1).reshape(b, 216, 512)
        z = h.decoder(tgt=q, memory=mem)
        return h.coord_head(h.norm(z))


@torch.no_grad()
def output(net, db, inds, flags, pics=None, prompt=None):
    net.eval()
    batches = []
    for a in range(0, len(inds), BATCH):
        b = inds[a : a + BATCH]
        other = pics[a : a + BATCH] if pics is not None else None
        batches.append(net(*db.get(b, *flags, pics=other, prompt=prompt)))
    return torch.cat(batches, 0)


def saved(out, model, cfg, epoch, m):
    temp = out / "best.partial"
    torch.save(dict(config=cfg, epoch=epoch, dev=m, state=model.state_dict()), temp)
    temp.replace(out / "best.pt")


def train(db, tag, seed):
    out = P / "results" / f"{tag}_{seed}"
    if (out / "finished.json").exists():
        old = read(out / "finished.json")
        assert old["weights_sha256"] == sha(out / "best.pt") and old["trainer"] == sha("train.py")
        return
    out.mkdir(exist_ok=False)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    n, *flags = GROUPS[tag]
    ids = db.indices("train", n)
    val = db.indices("dev")
    assert len(ids) == n and len(val) == 200
    setseed(seed)
    net = Forecast().to(device())
    init = statehash(net)
    if not flags[2]:
        net.word.requires_grad_(False)
    if not flags[1]:
        net.hist.requires_grad_(False)
    if not flags[0]:
        net.head.memory_proj.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    rng = random.Random(seed)
    cfg = dict(
        name=tag,
        seed=seed,
        samples=n,
        frames=flags[0],
        history=flags[1],
        weak_command=flags[2],
        learning_rate=LR,
        rounds=ROUNDS,
        batch=BATCH,
        exposures=10000,
        updates=630,
        params=sum(p.numel() for p in params),
        init=init,
        split_sha256=sha("locked.jsonl"),
        trainer=sha("train.py"),
        select="minimum dev ADE",
    )
    write(out / "config.json", cfg)
    best = math.inf
    curve = []
    updates = 0
    for epoch in range(1, ROUNDS + 1):
        net.train()
        order = []
        for _ in range(1000 // n):
            perm = ids.copy()
            rng.shuffle(perm)
            order.extend(perm)
        assert len(order) == 1000
        total = 0
        for a in range(0, len(order), BATCH):
            q = order[a : a + BATCH]
            opt.zero_grad(set_to_none=True)
            yy = net(*db.get(q, *flags))
            loss = F.smooth_l1_loss(yy, db.gt[q])
            loss.backward()
            if updates == 0:
                checks = {
                    k: float(x.grad.norm().item())
                    for k, x in net.named_parameters()
                    if x.requires_grad
                    and k
                    in (
                        "head.memory_proj.1.weight",
                        "hist.weight",
                        "word.weight",
                        "head.traj_tokens",
                        "timecode",
                    )
                }
                for k, enabled in zip(
                    ("head.memory_proj.1.weight", "hist.weight", "word.weight"), flags
                ):
                    if enabled:
                        assert checks[k] > 0, checks
                write(out / "grads.json", checks)
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            updates += 1
            total = total + loss.detach() * len(q)
        pred = output(net, db, val, flags)
        err = torch.linalg.vector_norm(pred - db.gt[val], dim=-1)
        m = dict(
            ade=err.mean().item(),
            fde=err[:, -1].mean().item(),
            loss=F.smooth_l1_loss(pred, db.gt[val]).item(),
        )
        rec = dict(round=epoch, updates=updates, loss=total.item() / len(order), dev=m)
        curve.append(rec)
        jsonl(out / "curve.jsonl", curve)
        if m["ade"] < best:
            best = m["ade"]
            saved(out, net, cfg, epoch, m)
        print(
            f"{tag} {seed} round {epoch} loss {rec['loss']:.4f} dev {m['ade']:.4f} {m['fde']:.4f}",
            flush=True,
        )
    assert updates == 630
    chosen = load_tensor(out / "best.pt")
    net.load_state_dict(chosen["state"])
    pred = output(net, db, val, flags)
    assert abs(torch.linalg.vector_norm(pred - db.gt[val], dim=-1).mean().item() - best) < 1e-5
    rep = dict(
        weights_sha256=sha(out / "best.pt"),
        trainer=sha("train.py"),
        best=chosen["epoch"],
        dev_ade=best,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        seconds=time.perf_counter() - start,
    )
    print("DONE", tag, seed, rep, flush=True)
    write(out / "finished.json", rep)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    db = Inputs()
    for seed in SEEDS:
        for tag in GROUPS:
            train(db, tag, seed)
    print("TRAIN_OK")

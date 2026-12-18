"""Post-hoc image order diagnostic. Keep current frame and original slot durations fixed."""

import flow
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib


def pair(i):
    r = flow.R[i]
    a, b = r["hist"]
    aa, bb, cc = [flow.gray(t) for t in (a["t"], b["t"], r["token"])]
    return np.stack([flow.motion(aa, bb, a["dt"] - b["dt"]), flow.motion(bb, cc, -a["dt"])])


def main():
    selected = [i for i, r in enumerate(flow.R) if r["split"] == "holdout"]
    with ProcessPoolExecutor(5, initializer=flow.init) as pool:
        x = np.stack(list(pool.map(pair, selected, chunksize=5)))
    import torch
    import motion as m
    import train

    torch.set_float32_matmul_precision("high")
    db = m.NewBank()
    ix = db.indices("holdout")
    assert ix == selected and x.shape == (300, 2, 72, 12)
    current = db.bank[ix, 2].clone()
    db.bank[ix, :2] = db.bank[ix, :2].flip(1)
    assert torch.equal(current, db.bank[ix, 2])
    db.flow["flow"][ix] = torch.tensor(x, device="cuda")
    summary = {}
    gt = db.gt[ix].cpu().numpy()
    with torch.no_grad():
        for g in ["K", "L", "W", *m.CFG]:
            for s in m.SEEDS:
                name = f"{g}_{s}"
                old = g not in m.CFG
                p = (m.P / "results" if old else m.R) / name
                net = (m.Forecast() if old else m.MotionNet(g)).cuda()
                net.load_state_dict(m.load_tensor(p / "best.pt")["state"])
                pred = (
                    train.output(net, db, ix, train.GROUPS[g][1:])
                    if old
                    else m.infer(net, db, ix)[0]
                )
                summary[name] = pred.cpu().numpy()
                assert np.isfinite(summary[name]).all()
                print(name, float(np.linalg.norm(summary[name] - gt, axis=2).mean()))
    target = m.D / "swap.npz"
    np.savez_compressed(target, tokens=np.array([db.rows[j]["token"] for j in ix]), **summary)
    target.with_suffix(".sha256").write_text(m.sha(target) + "  swap.npz\n")
    print("SWAP_OK")


if __name__ == "__main__":
    main()

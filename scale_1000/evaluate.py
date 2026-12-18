"""Single final comparison on untouched holdout logs after all seed and group weights are fixed."""

from train import *
from extract import Sources, prepare, encode, text_table, verify
from scipy.optimize import linear_sum_assignment
from collections import Counter
import zipfile, gc


def metric(points, true):
    d = np.linalg.norm(np.asarray(points) - true, axis=2)
    assert d.shape == (300, 6) and np.isfinite(d).all()
    return dict(
        ade=float(d.mean()),
        fde=float(d[:, -1].mean()),
        hit2=float((d[:, -1] <= 2).mean()),
        hit4=float((d[:, -1] <= 4).mean()),
        at_s=d.mean(0).tolist(),
    )


@torch.no_grad()
def fresh(db, indices):
    # Compare independent recomputation with the frozen features for three holdout triplets.
    current_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    sources = Sources(verify())
    model, proc, temp = prepare(768)
    fresh_words = text_table(model, proc)
    assert torch.allclose(fresh_words, db.words.cpu(), atol=1e-6, rtol=1e-6)
    seen = []
    checks = []
    for i in (indices[0], indices[len(indices) // 2], indices[-1]):
        tokens = triplet(db.rows[i])
        batch = [sources.image(t) for t in tokens]
        b = proc(text=[temp] * 3, images=batch, padding=True, return_tensors="pt")
        new = encode(model, b)
        old = db.bank[i].cpu()
        sim = F.cosine_similarity(new.float().flatten(1), old.float().flatten(1)).tolist()
        print("THREE_FRAME_RECHECK", i, sim, flush=True)
        # Reproduce the original preprocessing batch of six. Run the individual
        # triplet two times in the same batch as a check against cross-example effects.
        order = [i // 2 * 2, i // 2 * 2 + 1]
        full = [sources.image(t) for n in order for t in triplet(db.rows[n])]
        z = encode(model, proc(text=[temp] * 6, images=full, padding=True, return_tensors="pt"))
        replay = z[3 * (i % 2) : 3 * (1 + i % 2)]
        repeat = encode(
            model, proc(text=[temp] * 6, images=batch + batch, padding=True, return_tensors="pt")
        )
        repeat_sim = F.cosine_similarity(
            repeat[:3].float().flatten(1), repeat[3:].float().flatten(1)
        ).tolist()
        comp = F.cosine_similarity(replay.float().flatten(1), old.float().flatten(1)).tolist()
        neighbor = F.cosine_similarity(
            repeat[:3].float().flatten(1), old.float().flatten(1)
        ).tolist()
        print(
            "SIX_FRAME_RECHECK",
            i,
            comp,
            "SAME_IMAGE",
            repeat_sim,
            "NEIGHBOR",
            neighbor,
            "EXACT",
            torch.equal(replay, old),
            flush=True,
        )
        assert min(comp) > 0.999 and min(repeat_sim) > 0.999 and min(neighbor) > 0.999
        assert (
            torch.equal(replay, old)
            and torch.equal(repeat[:3], old)
            and torch.equal(repeat[3:], old)
        )
        seen.append([i, replay, new])
        checks.append(
            dict(
                index=i,
                minimum_cosine=min(comp),
                equal=torch.equal(replay, old),
                triplet_min_cos=min(sim),
                repeat_min_cos=min(repeat_sim),
                neighbor_min_cos=min(neighbor),
            )
        )
    write("data/fresh_features.json", checks)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.set_float32_matmul_precision(current_precision)
    return seen


@torch.no_grad()
def evaluate():
    summary = []
    for s in SEEDS:
        hashes = set()
        for g in GROUPS:
            r = P / "results" / f"{g}_{s}"
            fin = read(r / "finished.json")
            assert fin["weights_sha256"] == sha(r / "best.pt")
            cfg = read(r / "config.json")
            assert cfg["split_sha256"] == sha("locked.jsonl") and cfg["trainer"] == sha("train.py")
            hashes.add(cfg["init"])
        assert len(hashes) == 1
    db = Inputs()
    ix = db.indices("holdout")
    assert len(ix) == 300
    gt = db.gt[ix].cpu().numpy().astype(np.float64)
    speed = np.vstack([np.array(history(db.rows[i])[-2:]) * [10, 3] for i in ix])
    vel = np.linalg.norm(speed, axis=1)
    logs = np.array([db.rows[i]["log"] for i in ix])
    costs = np.abs(vel[:, None] - vel[None, :])
    costs[logs[:, None] == logs[None, :]] = 1e6
    a, b = linear_sum_assignment(costs)
    assert (a == np.arange(len(ix))).all() and (logs != logs[b]).all()
    pics = [ix[n] for n in b]
    write(
        "data/matching.json",
        dict(
            tokens=[db.rows[j]["token"] for j in ix],
            donors=[db.rows[j]["token"] for j in pics],
            mean_speed_difference=float(costs[a, b].mean()),
        ),
    )
    selected = fresh(db, ix)
    indices = [j[0] for j in selected]
    observed = []
    for s in SEEDS:
        for g, (n, *flags) in GROUPS.items():
            r = P / "results" / f"{g}_{s}"
            best = load_tensor(r / "best.pt")
            network = Forecast().to(device())
            network.load_state_dict(best["state"], strict=True)
            curve = list(map(json.loads, (r / "curve.jsonl").read_text().splitlines()))
            assert (
                len(curve) == ROUNDS
                and best["epoch"] == min(curve, key=lambda c: c["dev"]["ade"])["round"]
            )
            pred = output(network, db, ix, flags).cpu().numpy()
            data = {"original": pred}
            if flags[0]:
                data["shuffled"] = output(network, db, ix, flags, pics=pics).cpu().numpy()
            if flags[0] == 3:
                data["repeat_current"] = output(network, db, ix, [1, *flags[1:]]).cpu().numpy()
                keep = db.bank[ix].clone()
                db.bank[ix] = keep.flip(1)
                data["reverse"] = output(network, db, ix, flags).cpu().numpy()
                db.bank[ix] = keep
                del keep
            if flags[2]:
                for cmd in ["none", "straight", "left", "right"]:
                    data[cmd] = output(network, db, ix, flags, prompt=cmd).cpu().numpy()
            # Original inputs restored before the cache check.
            assert np.array_equal(pred, output(network, db, ix, flags).cpu().numpy())
            keep = db.bank[indices].clone()
            for i, nw, _ in selected:
                db.bank[i] = nw.cuda()
            y = output(network, db, indices, flags).cpu().numpy()
            for i, _, three in selected:
                db.bank[i] = three.cuda()
            y3 = output(network, db, indices, flags).cpu().numpy()
            db.bank[indices] = keep
            delta = np.linalg.norm(y - pred[[0, len(ix) // 2, -1]], axis=-1)
            assert np.isfinite(delta).all() and delta.max() < 0.05, (s, g, delta.max())
            alt = np.linalg.norm(y - y3, axis=-1)
            observed.append(
                dict(
                    seed=s,
                    group=g,
                    checks=3,
                    max_delta_m=float(delta.max()),
                    three_vs_six_mean_m=float(alt.mean()),
                    three_vs_six_max_m=float(alt.max()),
                )
            )
            np.savez_compressed(r / "holdout.npz", **data)
            report = {k: metric(v, gt) for k, v in data.items()}
            write(r / "metrics.json", report)
            summary.append(dict(seed=s, group=g, selected=best["epoch"], **report["original"]))
            print(
                "SCORED",
                g,
                s,
                "ADE %.5f FDE %.5f delta %.6f"
                % (report["original"]["ade"], report["original"]["fde"], delta.max()),
                flush=True,
            )
    write("data/reloaded.json", observed)
    write("data/overview.json", summary)
    print("EVAL_OK", flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    evaluate()

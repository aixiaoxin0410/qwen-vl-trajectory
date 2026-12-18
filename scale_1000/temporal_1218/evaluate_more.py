"""Score frozen weights and run paired image and prompt perturbations."""

from motion import *
import zipfile


def score(ps, gt):
    vec = ps - gt
    d = np.linalg.norm(vec, axis=2)
    assert d.shape == (300, 6) and np.isfinite(d).all()
    return dict(
        ade=float(d.mean()),
        fde=float(d[:, -1].mean()),
        hit2=float((d[:, -1] <= 2).mean()),
        forward3=float(abs(vec[:, -1, 0]).mean()),
        lateral3=float(abs(vec[:, -1, 1]).mean()),
        horizons=d.mean(0).tolist(),
    )


def bundle(stem, files):
    table = {}
    path = D / (stem + ".zip")
    with zipfile.ZipFile(
        path.with_suffix(".partial"), "w", zipfile.ZIP_DEFLATED, compresslevel=1
    ) as z:
        for f in sorted(set(files)):
            if not f.is_file():
                continue
            assert f.resolve().is_relative_to(D) and not f.is_symlink()
            n = f.relative_to(D).as_posix()
            table[n] = sha(f)
            z.write(f, n)
        z.writestr(stem + "_manifest.json", json.dumps(table, indent=1))
    path.with_suffix(".partial").replace(path)
    path.with_suffix(".sha256").write_text(sha(path) + "  " + path.name + "\n")
    print("PACKAGE", stem, len(table), path.stat().st_size, flush=True)


def run():
    torch.set_float32_matmul_precision("high")
    assert len(list(R.glob("*/done.json"))) == 24
    db = NewBank()
    ix = db.indices("holdout")
    val = db.indices("dev")
    codes = {db.rows[i]["token"]: i for i in ix}
    m = read(P / "data/matching.json")
    assert list(codes) == m["tokens"] and len(ix) == 300
    donors = [codes[k] for k in m["donors"]]
    assert sorted(donors) == ix and all(
        db.rows[a]["log"] != db.rows[b]["log"] for a, b in zip(ix, donors)
    )
    gt = db.gt[ix].cpu().numpy().astype("float64")
    summary = []
    weights = []
    for s in SEEDS:
        for g in CFG:
            dest = R / f"{g}_{s}"
            ck = load_tensor(dest / "best.pt")
            weights.append(dest / "best.pt")
            assert read(dest / "done.json")["sha"] == sha(dest / "best.pt")
            assert ck["config"]["trainer"] == sha(D / "motion.py") and ck["config"]["split"] == sha(
                P / "locked.jsonl"
            )
            curve = [json.loads(line) for line in (dest / "curve.jsonl").read_text().splitlines()]
            assert (
                len(curve) == 10
                and ck["epoch"] == min(curve, key=lambda a: a["dev"]["ade"])["round"]
            )
            net = MotionNet(g).cuda()
            net.load_state_dict(ck["state"])
            check = infer(net, db, val)[0]
            assert (
                abs(
                    float(torch.linalg.vector_norm(check - db.gt[val], dim=-1).mean())
                    - ck["dev"]["ade"]
                )
                < 1e-5
            )
            orig, aux, gate = infer(net, db, ix)
            assert torch.allclose(infer(net, db, ix)[0], orig, atol=1e-5)
            out = {
                "original": orig.cpu().numpy(),
                "shuffled": infer(net, db, ix, donors=donors)[0].cpu().numpy(),
            }
            for v in ["repeat", "reverse"] + (["none", *KEYS] if net.flags[0] else []):
                out["repeat_current" if v == "repeat" else v] = (
                    infer(net, db, ix, variant=v)[0].cpu().numpy()
                )
            metrics = {k: score(a, gt) for k, a in out.items()}
            diag = {}
            if gate is not None:
                diag.update(
                    gate=gate.mean((0, 1)).tolist(),
                    lr_lat=float((out["left"][:, -1, 1] - out["right"][:, -1, 1]).mean()),
                )
                out["gate"] = gate.cpu().numpy()
            if aux is not None:
                diag.update(
                    aux_mae=(
                        abs(aux - db.ego_targets[ix]).mean(0)
                        * torch.tensor([10, 30], device="cuda")
                    ).tolist()
                )
                out["aux"] = aux.cpu().numpy()
            np.savez_compressed(dest / "holdout.npz", **out)
            summary.append(dict(group=g, seed=s, metrics=metrics, diag=diag, dev=ck["dev"]))
            print(g, s, metrics["original"]["ade"], metrics["original"]["fde"], flush=True)
    write(D / "evaluation.json", summary)
    files = [f for f in R.glob("*/*") if f.suffix in {".json", ".jsonl", ".npz"}] + [
        D / "evaluation.json",
        *D.glob("*.py"),
        *D.glob("*.sh"),
        *D.glob("data/*"),
        *(D / "logs" / f for f in ["flow.log", "train.log", "reverse.log"]),
    ]
    bundle("stats_more", files)
    bundle("weights_more", weights)
    print("EVAL_OK", flush=True)


if __name__ == "__main__":
    run()

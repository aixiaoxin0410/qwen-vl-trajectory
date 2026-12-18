from flow import *


def backward(i):
    import flow

    rec = flow.R[i]
    a, b = rec["hist"]
    images = [flow.gray(t) for t in (rec["token"], a["t"], b["t"])]
    return np.stack(
        [
            flow.motion(images[0], images[1], -a["dt"]),
            flow.motion(images[1], images[2], a["dt"] - b["dt"]),
        ]
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(6, initializer=init) as pool:
        y = np.stack(list(pool.map(backward, range(len(R)), chunksize=6)))
    assert y.shape == (1500, 2, 72, 12) and np.isfinite(y).all()
    np.savez_compressed(
        HERE / "data/reverse.npz", features=y, tokens=np.array([r["token"] for r in R])
    )
    print("REVERSE_OK", y.shape)

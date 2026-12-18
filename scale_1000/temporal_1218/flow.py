"""Create a 6x12 grid of global and residual optical flow from the two past-to-current intervals."""

from pathlib import Path
import os, sys
import numpy as np, cv2, hashlib, json, zipfile, time
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
R = [json.loads(x) for x in (BASE / "locked.jsonl").read_text(encoding="utf8").splitlines()]
assert len(R) == 1500
M = json.loads((BASE / "image_manifest.json").read_text())


def init():
    global z, algo
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    z = zipfile.ZipFile(BASE / "front4500.zip")
    algo = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)


def gray(k):
    b = z.read(k + ".jpg")
    assert hashlib.sha256(b).hexdigest() == M[k]["sha"]
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert im.shape == (900, 1600)
    return cv2.resize(im, (384, 216), interpolation=cv2.INTER_AREA)


def motion(a, b, dt):
    f = algo.calc(a, b, None)
    # Estimate camera-dominated global 2D motion robustly. Not metric ego compensation.
    yy, xx = np.mgrid[0:216, 0:384].astype("float32")
    xy = np.stack([xx, yy], -1)
    sub = xy[5::10, 5::10].reshape(-1, 2)
    v = f[5::10, 5::10].reshape(-1, 2)
    A, inl = cv2.estimateAffinePartial2D(
        sub, sub + v, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=500
    )
    if A is None:
        glob = np.broadcast_to(np.median(v, axis=0), f.shape)
    else:
        glob = xy @ A[:, :2].T + A[:, 2] - xy

    def pool(t):
        q = t.reshape(6, 36, 12, 32, 2).transpose(0, 2, 1, 3, 4).reshape(72, -1, 2)
        return np.concatenate([np.mean(q, 1), np.std(q, 1), np.mean(np.abs(q), 1)], 1)

    return np.clip(np.concatenate([pool(f), pool(f - glob)], 1) / (dt * 20), -5, 5).astype(
        np.float32
    )


def one(i):
    r = R[i]
    h1, h2 = r["hist"]
    assert h2["dt"] < h1["dt"] < 0
    v = [gray(x) for x in [h2["t"], h1["t"], r["token"]]]
    return np.stack((motion(v[0], v[1], h1["dt"] - h2["dt"]), motion(v[1], v[2], -h1["dt"])))


if __name__ == "__main__":
    t = time.time()
    data = []
    with ProcessPoolExecutor(6, initializer=init) as p:
        for i, q in enumerate(p.map(one, range(len(R)), chunksize=6), 1):
            data.append(q)
            if i % 200 == 0:
                print("processed", i, round(time.time() - t, 2), flush=True)
    x = np.stack(data)
    assert x.shape == (1500, 2, 72, 12) and np.isfinite(x).all()
    np.savez_compressed(
        HERE / "data/flow.npz", features=x, tokens=np.array([r["token"] for r in R])
    )
    print("FLOW_OK", x.shape, round(time.time() - t, 3), cv2.__version__)

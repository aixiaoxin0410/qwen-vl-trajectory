"""Freeze Qwen2.5-VL-3B and extract identical image embeddings for single- and three-frame experiments.
Image processing is independent per timestamp. No target or instruction is passed to the image encoder.
"""

from pathlib import Path
import argparse, json, hashlib, sys, time, io, os, zipfile, gc, math
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
import torch, torch.nn.functional as F

P = Path(__file__).resolve().parent
os.chdir(P)
sys.path.insert(0, str(P.parent))
from trajectory_model import load_backbone_and_processor

MODEL = Path("../../models/Qwen2.5-VL-3B-Instruct")


def read(f):
    return json.loads(Path(f).read_text(encoding="utf8"))


def sha(f):
    with open(f, "rb") as z:
        return hashlib.file_digest(z, "sha256").hexdigest()


def records():
    return [json.loads(s) for s in Path("locked.jsonl").read_text().splitlines()]


def triplet(r):
    assert len(r["hist"]) == 2 and r["hist"][1]["dt"] < r["hist"][0]["dt"] < 0
    return [r["hist"][1]["t"], r["hist"][0]["t"], r["token"]]


def verify():
    assert read("lock_stats.json")["sha256"] == sha("locked.jsonl")
    assert sha("front4500.zip") == Path("images.sha256").read_text().split()[0]
    entries = read("image_manifest.json")
    ts = [t for r in records() for t in triplet(r)]
    assert (
        len(ts)
        == len(set(ts))
        == len(entries)
        == len(set(v["sha"] for v in entries.values()))
        == 4500
    )
    assert set(ts) == set(entries)
    with zipfile.ZipFile("front4500.zip") as z:
        assert {t + ".jpg" for t in ts} == set(z.namelist())
    print("VERIFY_OK", len(ts), flush=True)
    return entries


class Sources:
    def __init__(self, m):
        self.z = zipfile.ZipFile("front4500.zip")
        self.m = m

    def image(self, t):
        buf = self.z.read(t + ".jpg")
        assert hashlib.sha256(buf).hexdigest() == self.m[t]["sha"]
        with Image.open(io.BytesIO(buf)) as im:
            assert im.size == (1600, 900)
            return im.convert("RGB")


def prepare(max_tokens):
    model, processor = load_backbone_and_processor(str(MODEL), torch.device("cuda"), max_tokens)
    model.eval().requires_grad_(False)
    template = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}]}],
        tokenize=False,
        add_generation_prompt=False,
    )
    assert "驾驶" not in template and "image_pad" in template
    return model, processor, template


@torch.no_grad()
def encode(model, b):
    batch = {k: v.cuda(non_blocking=True) for k, v in b.items() if torch.is_tensor(v)}
    ids = batch["input_ids"]
    flag = ids == model.config.image_token_id
    t, h, w = b["image_grid_thw"][0].tolist()
    assert t == 1 and (b["image_grid_thw"] == b["image_grid_thw"][:1]).all()
    h //= 2
    w //= 2
    assert (flag.sum(1) == h * w).all().item()
    z = model(**batch, return_dict=True, use_cache=False).last_hidden_state
    # Use only spatial image tokens. Token order is row-major after Qwen's merge.
    z = z[flag].reshape(len(ids), h, w, -1).permute(0, 3, 1, 2)
    pooled = F.adaptive_avg_pool2d(z.float(), (6, 12)).flatten(2).transpose(1, 2).contiguous()
    assert pooled.shape == (len(ids), 72, 2048) and torch.isfinite(pooled).all()
    return pooled.bfloat16().cpu()


@torch.no_grad()
def text_table(model, proc):
    # Standalone text features, not label IDs. No image or future coordinates.
    em = []
    labels = ["保持直行", "向左行驶", "向右行驶"]
    for label in labels:
        ids = proc.tokenizer(label, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        z = model.language_model(
            input_ids=ids, use_cache=False, return_dict=True
        ).last_hidden_state.float()
        em.append(z[0, -1].cpu())
    v = torch.stack(em)
    # Same centering for the three fixed strings; never fit feature transforms on holdout.
    v = F.layer_norm(v - v.mean(0, keepdim=True), (2048,))
    assert len(torch.unique(v, dim=0)) == 3 and v.shape == (3, 2048)
    return v


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--batch", type=int, default=6)
    a.add_argument("--max-tokens", type=int, default=768)
    args = a.parse_args()
    m = verify()
    imgs = Sources(m)
    rs = records()
    cache = Path("cache")
    cache.mkdir(exist_ok=True)
    model, proc, template = prepare(args.max_tokens)
    txt = text_table(model, proc)
    print("TEXT_TABLE", tuple(txt.shape), "gpu", torch.cuda.get_device_name(), flush=True)
    tok = [t for r in rs for t in triplet(r)]
    n = len(tok)

    def data(sub):
        return proc(
            text=[template] * len(sub),
            images=[imgs.image(t) for t in sub],
            padding=True,
            return_tensors="pt",
        )

    bs = args.batch
    chunk = 90
    start = time.monotonic()
    for off in range(0, n, chunk):
        dest = cache / f"block_{off:04d}.pt"
        if dest.is_file():
            old = torch.load(dest, map_location="cpu", weights_only=True)
            assert old["tokens"] == tok[off : off + chunk] and old["max_tokens"] == args.max_tokens
            continue
        parts = [tok[j : min(j + bs, off + chunk, n)] for j in range(off, min(off + chunk, n), bs)]
        features = []
        with ThreadPoolExecutor(2) as pool:
            queue = [pool.submit(data, rows) for rows in parts[:2]]
            for j, sub in enumerate(parts):
                b = queue.pop(0).result()
                if j + 2 < len(parts):
                    queue.append(pool.submit(data, parts[j + 2]))
                if not off and not j:
                    print(
                        "IMAGE_GRID",
                        b["image_grid_thw"][0].tolist(),
                        tuple(b["input_ids"].shape),
                        flush=True,
                    )
                features.append(encode(model, b))
        q = torch.cat(features, dim=0)
        assert len(q) == len(tok[off : off + chunk])
        torch.save(
            dict(features=q, tokens=tok[off : off + chunk], max_tokens=args.max_tokens),
            dest.with_suffix(".partial"),
        )
        dest.with_suffix(".partial").replace(dest)
        print(
            "ENCODED",
            off + len(q),
            "/",
            n,
            "seconds",
            round(time.monotonic() - start, 2),
            "peak MiB",
            round(torch.cuda.max_memory_allocated() / 2**20),
            flush=True,
        )
    torch.save(txt, cache / "text.pt")
    print("FEATURES_OK", n, flush=True)


if __name__ == "__main__":
    main()

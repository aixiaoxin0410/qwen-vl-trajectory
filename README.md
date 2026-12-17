# Qwen Trajectory Scale

**Do extra front-camera frames help when past ego motion is already known?** This repository compares frozen Qwen2.5-VL visual features, ego history and explicit weak language cues for 3-second ego-trajectory regression on a custom nuScenes subset.

![Training size and modality comparison](results_public/summary.svg)

## Findings

- Increasing the single-frame + history training set from 250 to 1,000 anchors reduced mean ADE by 12.1% under the same optimizer-step budget. The 300 evaluation anchors cover 104 scenes from 14 driving logs.
- Adding two past images to the latest image changed mean ADE by −0.0002 m. Replacing images with speed-matched clips from other logs raised the three-frame model’s ADE by 0.155 m. Sensitivity to the image and a net benefit over a history-only model are distinct questions.
- The history-only model had lower ADE than the learned visual models. The one-frame model had the lowest mean final displacement error. A simple constant-turn reference also remained competitive.
- Our text branch responds to directions but did not improve ADE. The three directions are weak labels inferred from future poses. They are an **oracle control**, unsuitable as a claim of deployment-time navigation performance.

### Results on a fixed holdout

| Group | Inputs | Training anchors | ADE, m ↓ | FDE, m ↓ |
|---|---|---:|---:|---:|
| J250 | 1 image + history | 250 | 1.521 | 3.097 |
| J500 | 1 image + history | 500 | 1.474 | 3.004 |
| J | 1 image + history | 1,000 | 1.336 | 2.661 |
| I | history only | 1,000 | 1.302 | 2.725 |
| K | 3 images + history | 1,000 | 1.336 | 2.705 |
| L | 3 images + history + oracle direction | 1,000 | 1.601 | 3.012 |
| V | 1 image only | 1,000 | 3.398 | 5.900 |
| W | 3 images only | 1,000 | 3.251 | 5.682 |
| CV | constant velocity vector | — | 1.399 | 2.999 |
| CTRV | constant speed and turn rate | — | 1.291 | 2.833 |

See [per-seed results](results_public/per_seed.csv), [input interventions](results_public/interventions.csv), [paired intervals](results_public/paired.csv), [model selection](results_public/training.csv) and [aggregate metrics](results_public/metrics.csv).

## Quick check without video data, model files or GPU

Run the following from the repository root with Python 3.12. It checks the 24 result rows against 240 development records, validates roster cardinalities, and regenerates the SVG above.

```bash
python check_results.py
```

## Protocol

**Data.** Each anchor has two previous CAM_FRONT keyframes and six future poses. Pose translations are expressed in the current ego frame, x forward, y left, in meters. The nominal future times are 0.5 through 3.0 seconds. Labels use the recorded keyframes within a ±0.20 s tolerance. Low-motion windows under 2 m net travel and ambiguous labels are excluded. A lane search rejects disconnected endpoints. Missing lane matches are retained and recorded, affecting nine training samples.

**Splits.** Training and development use disjoint official training logs. The comparison subset uses official validation logs excluded from earlier pilot work. No log, scene, front image or anchor is shared across the three roles. The train/dev/holdout sizes are 1,000 / 200 / 300 with 452 / 184 / 104 scenes. Train stages are nested with a 60/20/20 straight/left/right mix. At most four anchors are used per scene. Adjacent selected anchors in a scene are at least 3.2 seconds apart. This is a project benchmark, not an official nuScenes leaderboard result.

**Model.** A frozen BF16 Qwen2.5-VL-3B-Instruct independently encodes each image. Each frame’s spatial image states are pooled to 6 × 12 tokens. A shared projection and learned temporal slot embeddings feed a two-layer, 512-dimensional Transformer decoder with six learned queries. The single-frame model broadcasts the current image into the three slots. The history-only model has constant memory and never reads image features in its forward pass. The three-frame model reads frames in chronological order. This is feature-level temporal fusion. The optional 12-D history vector and frozen text embedding are projected additively into the queries. Text feature construction uses only three fixed strings.

**Budget.** Each run sees 10,000 examples over 10 validation rounds and uses 630 AdamW steps. Batch size 16 with a final partial batch per round, learning rate 1e-4, weight decay 0.01, gradient norm limit 1.0. Seeds 42, 43 and 44 use paired decoder initializations. Only the lowest development ADE checkpoint enters the final comparison. ADE averages six planar distances, FDE uses the last one. Paired 95% intervals use 5,000 bootstrap draws of entire driving logs, averaging over seeds within each anchor first. Fourteen logs limit precision.

**Reproducibility.** Use a feature batch of six as in encode.sh. Three replayed clips reproduced the cached embeddings exactly at six images per batch, including the neighbor-replacement check. Re-encoding with three images changed predictions by up to 1.26 m at one point over the sampled checks. Do not mix cached and differently batched features. Exact replication across hardware, kernels and library versions is not guaranteed.

## Reproduce with local assets

Obtain [nuScenes v1.0 trainval and map expansion 1.3](https://www.nuscenes.org/) under its applicable terms. Supply authorized copies of the metadata, CAM_FRONT keyframes and maps. Supply [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) separately. Keep model and data files outside version control.

```text
datasets/nuscenes/v1.0-trainval/*.json
datasets/nuscenes/samples/CAM_FRONT/*.jpg
datasets/nuscenes/maps/expansion/*.json
models/Qwen2.5-VL-3B-Instruct/
trajectory/experiment/
```

Use an NVIDIA Linux environment with Python 3.12. The run used a single RTX 4090 24 GiB, CUDA 12.8, PyTorch 2.9.0+cu128 and Transformers 4.57.6. The dependency file is a snapshot of that environment. Full nuScenes metadata loading requires sufficient host memory.

```bash
cd trajectory
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
cd experiment
../.venv/bin/python materialize.py ../../datasets/nuscenes
bash encode.sh > logs/encode.log 2>&1
bash run.sh > logs/train.log 2>&1
bash finish.sh > finish.log 2>&1
../.venv/bin/python score.py
```

The release helper maps each SHA-256 anchor fingerprint in `anchor_hashes.json` to the user’s local nuScenes metadata. It reconstructs coordinates, checks map eligibility and rejects duplicate images. This freezes the final split without bundling raw samples. The GPU run used preselected local inputs and a compact metadata reader. The local-data helper’s reconstructed history and target fields were checked against all 1,500 archived windows, but the entire GPU pipeline has not been repeated from a fresh checkout.

## Scope and attribution

The repository contains code, split fingerprints and aggregate results. It excludes raw images, per-frame outputs, local HTML reports, remote credentials and trained checkpoints. nuScenes belongs to its providers. Review its non-commercial use and attribution terms before redistributing derived artifacts. This research prototype does not estimate collisions or driving safety.

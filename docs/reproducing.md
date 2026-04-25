# Reproducing Benchmarks

All commands below assume a prepared Python environment with `pip install -e .[benchmarks]`.

## Current hardening host

The current remote hardening host is reachable as `szymon3`. The active staging layout there is:

```text
repo:     /data/jack.dabrowski/clostera/repo
datasets: /data/jack.dabrowski/clostera/datasets
results:  /data/jack.dabrowski/clostera/results
logs:     /data/jack.dabrowski/clostera/logs
venv:     /data/jack.dabrowski/clostera/venv
cache:    /data/jack.dabrowski/clostera/cache
tmp:      /data/jack.dabrowski/clostera/tmp
machine:  /data/jack.dabrowski/clostera/machine.yaml
```

Operational rules used for the hardening run:

- run benchmarks sequentially, never concurrently
- pin benchmark workers to `taskset -c 0-127`
- use exactly `128` threads for BLAS, OMP, and Rayon unless a sklearn sanity pass explicitly caps BLAS to `1`
- keep all downloads, artifacts, and scratch files under `~/data/clostera` on `szymon3`

## Hardware profile

```bash
python scripts/collect_hardware_profile.py \
  --output machine.yaml \
  --storage-path /data/clostera
```

## Track 1: FAISS head-to-head

```bash
python scripts/benchmark_faiss_head_to_head.py \
  --dataset sift1b \
  --base-bvecs /data/clostera/datasets/sift1b/bigann_base.bvecs \
  --float32-cache /data/clostera/datasets/sift1b/sift1b_base_10000000.f32 \
  --rows 10000000 \
  --output-json benchmarks/results/faiss-head-to-head-10m.json \
  --hardware-profile machine.yaml
```

## Track 2: labeled corpora

```bash
python scripts/build_labeled_dataset.py \
  --dataset fashion-mnist \
  --cache-root /data/clostera/cache/datasets \
  --output-dir /data/clostera/datasets/labeled/fashion-mnist

python scripts/benchmark_labeled_quality.py \
  --dataset-dir /data/clostera/datasets/labeled/fashion-mnist \
  --output-json benchmarks/results/labeled-quality.json \
  --hardware-profile machine.yaml
```

## Track 3: billion-vector run

```bash
python scripts/run_billion_benchmark.py \
  --dataset sift1b \
  --download-dir /data/clostera/datasets/sift1b \
  --output-json benchmarks/results/sift1b.json \
  --backends faiss,clostera-fastest,clostera-quality \
  --hardware-profile machine.yaml
```

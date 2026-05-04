# Large Synthetic Full-Scale Sweep

This sweep targets the sharded datasets under
`~/data/clostera/datasets/synthetic` on `szymon3`.

The `sample/` folders are only for `--mode smoke`. The production sweep reads
the full shard manifests, trains codec samples from the full dataset according
to the library defaults, encodes every shard, clusters the full encoded matrix,
and evaluates assignments against the full label shards.

## Scope

- Backends: Clostera and FAISS.
- Metrics: squared Euclidean and cosine for every synthetic family.
- K grid: true K plus configured multipliers, capped by `--max-k`.
- Full metrics: cluster objective over all vectors, ARI, NMI, V-measure,
  homogeneity, completeness, purity, final cluster count, min/max cluster size,
  contamination rows ignored for label metrics, and optional full
  reconstruction MSE.
- Codec caches: persistent full-dataset code memmaps under the sweep scratch
  directory, reused across compatible K rows and across resume runs.
- Timeout policy: the row timeout is fixed at 1800 seconds for every dataset,
  metric, K, backend, and variant. Reused codec time is counted against the
  same row budget before the distinct clustering/evaluation phase runs.
- Shared codec fit/encode phases are also capped at 1800 seconds, because a
  codec phase exceeding the row budget would make every dependent row timeout.
- Monotonic K pruning: after a setting times out at K=K1, larger scheduled K
  rows for the same dataset, metric, backend, method/variant, and codec group
  are marked as timeout failures without execution.

## Default Variants

Clostera rows:

- `clostera-dense-exact`: non-PQ dense KMeans trained on the default sampled
  rows and evaluated by streaming assignment over the full dataset.
- `clostera-dense-exact-random`: dense KMeans with random initialization.
- `clostera-dense-exact-faisslike`: dense KMeans with random init, BLAS
  assignment, and sharded updates.
- `clostera-dense-exact-sharded`: dense KMeans with sharded updates.
- `clostera-dense-exact-row`: dense KMeans with row assignment.
- `clostera-dense-exact-blas`: dense KMeans with BLAS assignment.
- `clostera-dense-exact-nredo`: dense KMeans with multiple restarts.
- `clostera-dense-exact-bound`: dense KMeans with early-abandon enabled.
- `clostera-default`: OPQ + auto quality mode, which resolves to ADC for
  sharded codes because raw vectors are streamed rather than materialized.
- `clostera-fastest`: PQ8 compressed assignment.
- `fastest+pq4-fastscan`: PQ4 compressed assignment with the packed/fastscan
  environment enabled.
- `quality+adc`: explicit ADC quality path.
- `quality+adc+nredo`: ADC with multiple restarts.
- `quality+adc+pq4-fastscan`: PQ4 ADC path with fastscan enabled.
- `quality+adc+pq4-fastscan-lut-cluster`: PQ4 ADC with cluster-calibrated LUTs.
- Auto-K: `clostera-auto-default` and `clostera-auto-pq4-fastscan`.

FAISS rows:

- `faiss-pq8`
- `faiss-opq-pq8`
- `faiss-pq4`
- `faiss-opq-pq4`
- `faiss-kmeans`, attempted for every scheduled K. The row either finishes,
  times out, or fails under the same 1800 second row budget as everything else.

FAISS codec and clustering objects keep FAISS defaults. Dense FAISS KMeans
uses FAISS' sampled training behavior and streams full-dataset assignment;
there is no separate dense-size pre-exclusion gate.

## Prepared Launch

Generate the schedule on `szymon3`:

```bash
cd /data/jack.dabrowski/clostera/repo
source /data/jack.dabrowski/clostera/venv/bin/activate
python scripts/schedule_synthetic_large_scale_sweep.py
```

This writes a JSON manifest and executable shell script under
`benchmarks/schedules/`. It does not launch the sweep.

Smoke-test the harness without touching the full shards:

```bash
python scripts/benchmark_synthetic_large_scale_sweep.py \
  --synthetic-root /home/jack.dabrowski/data/clostera/datasets/synthetic \
  --output-json /data/jack.dabrowski/clostera/results/synthetic-smoke.json \
  --scratch-dir /data/jack.dabrowski/clostera/tmp/synthetic-smoke \
  --mode smoke \
  --dry-run
```

Launch later, after the real-world sweep completes:

```bash
bash benchmarks/schedules/synthetic-large-scale-pareto-YYYYMMDD.sh
```

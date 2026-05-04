# cluster_harness

Deterministic synthetic dataset generation for benchmarking k-means and
cosine-similarity clustering at **100M–1B vectors × 1024+ dims**, with
ground-truth labels and a calibrated difficulty spread.

Built to refute the "synthetic = easy" folk wisdom: 16 families that
each stress a *specific* assumption real-world embeddings violate
(heavy tails, anisotropy, imbalance, hubness, manifold structure,
direction/magnitude entanglement, noise-dim dilution).

## Why this exists

Standard benchmarks (`make_blobs`, MNIST, 20NG) collapse to ~ARI 1.0
under any reasonable clusterer. They can't tell you whether
mini-batch k-means with k-means++ init is better than Elkan with
random init for *your* embeddings. A benchmark is only useful if
algorithms disagree on it.

This harness gives you 16 datasets where they will.

## Quickstart

```bash
# List available families
python -m harness.cli list

# Inspect a family's defaults
python -m harness.cli info anisotropic_powerlaw

# Generate one family at 100M points (takes ~1-2h on a single machine
# for Gaussian families at d=1024, longer for vMF/manifold)
python -m harness.cli generate iso_gaussian_zipf \
    --output /data/bench --n 100000000 --workers 16

# Generate everything (will produce ~6 TB at 100M each, so be careful)
python -m harness.cli generate-all --output /data/bench --n 100000000 \
    --workers 16
```

Programmatic use:

```python
from harness import GenerationConfig, generate
from harness.families import DEFAULT_SPECS

cfg = GenerationConfig(
    family=DEFAULT_SPECS["mixed_curse"].with_overrides(
        n_components=512, params={"contamination_rate": 0.10},
    ),
    n_total=200_000_000,
    output_dir="/data/bench",
    shard_size=2_500_000,
    master_seed=0xBEEF,
)
report = generate(cfg, n_workers=16)
```

Reading back:

```python
from harness import DatasetReader

ds = DatasetReader("/data/bench/mixed_curse")
print(ds.n_total, ds.dim)             # 200000000, 1024
v0, l0 = ds.open_shard(0)              # numpy memmap, zero-copy
sample_v, sample_l = ds.open_sample()  # 100k random subset
```

## On-disk layout

```
/data/bench/{family}/
    metadata.json          # spec + config + seeds + schema
    manifest.json          # ordered shards w/ offsets
    shards/
        shard-00000000.vectors.f32   # raw float32, (n_shard, 1024) C-order
        shard-00000000.labels.i32    # raw int32, (n_shard,)
        ...
    sample/
        vectors.f32        # 100k random subset for fast iteration
        labels.i32
```

Files are raw memmappable bytes. **No Zarr or Parquet dependency** —
intentionally, so the data feeds directly into:

- FAISS (`faiss.read_VectorTransform` / direct memmap)
- DiskANN (raw f32 is the native input format)
- numpy (`np.memmap` zero-copy)
- Rust / C++ readers without Python in the loop

`labels = -1` denotes contamination (background noise); inlier labels
are `[0, K)`. Algorithms don't get told which is which.

## Families and what they break

| Family                          | K    | Stresses                                       |
|---------------------------------|------|------------------------------------------------|
| `iso_gaussian_balanced`         | 256  | Baseline; both methods should win              |
| `iso_gaussian_zipf`             | 256  | Cluster-balance bias                           |
| `anisotropic_powerlaw`          | 256  | Isotropy assumption (k-means)                  |
| `elongated_oriented`            | 256  | Cigar clusters → Voronoi cell mismatch         |
| `varying_density`               | 256  | Equal-variance assumption                      |
| `student_t_heavy_tail`          | 256  | Mean-based estimators under outliers           |
| `hierarchical_nested`           | 256  | K-resolution / merging                         |
| `subspace_clusters`             | 256  | Full-space Euclidean is inconsistent           |
| `noise_dim_dilution`            | 256  | Irrelevant features (32/1024 signal)           |
| `hub_inducing`                  | 256  | NN-based methods → hubness                     |
| `swiss_roll_lifted`             | 64   | Non-convex clusters                            |
| `torus_product`                 | 64   | Non-convex + periodic                          |
| `vmf_balanced`                  | 256  | Cosine baseline                                |
| `vmf_varying_concentration`     | 256  | Cosine equal-concentration assumption          |
| `magnitude_confound`            | 256  | **Adversarial vs cosine** (same dir, diff mag) |
| `mixed_curse`                   | 256  | Heavy tail + zipf + aniso + contam             |

## Determinism contract

Same `(master_seed, family_name, shard_id)` always produces identical
bytes, regardless of:

- generation order
- worker count / parallelism
- which other shards have been built
- which other families have been built

Cluster-level parameters (means, covariance factors, subspaces, vMF
directions) are derived from the FAMILY-level seed and are therefore
identical across all shards of a family. Per-shard randomness only
governs which points get sampled, never their cluster's identity.

This means you can:
- Resume interrupted 1B-vector runs (`shard_is_complete` checks file sizes)
- Parallelize across machines without coordination
- Reproduce a single shard for debugging (`builder(spec, seed, ShardSpec(0,n,0))`)

## Scale & capacity

Per family, float32:

| n_points | bytes (1024-D)  | shards (2.5M each)  | wall time (16 cores) |
|---------:|----------------:|--------------------:|---------------------:|
| 10M      | 40 GB           | 4                   | ~5 min               |
| 100M     | 400 GB          | 40                  | ~1 hour              |
| 1B       | 4 TB            | 400                 | ~10 hours            |

Numbers are ballpark for Gaussian / Student-t / vMF families. Manifold
families (`swiss_roll_lifted`, `torus_product`) cost ~2x more due to
3-D rejection sampling and the orthogonal-rotation lift. `vmf_*`
costs ~3x because of Wood's rejection sampler.

Storage tip: use a filesystem that won't fragment 4 TB of
write-once data (XFS, ext4 with extents, ZFS). Avoid network FS for
generation; rsync at the end.

## GPU acceleration (optional)

The samplers are pure numpy. For ~5–10× speedup on Gaussian / Student-t
families, swap `numpy` for `torch` / `cupy` inside `sampling/gaussian.py`:

- `rng.standard_normal(...)` → `torch.randn(..., generator=g, device='cuda')`
- `factor` matmul → `torch.matmul`
- writeback: `.cpu().numpy()` → memmap write

The hierarchical RNG keeps determinism IF the same library is used
end-to-end. Mixing torch + numpy will drift bytes (different PRNG
algorithms). Pin one.

vMF on GPU is awkward because of the rejection loop; we recommend
keeping vMF families on CPU.

## Evaluation

The harness ships ARI / NMI / cluster-recovery and a Bayes-optimal
oracle for the Gaussian + vMF families:

```python
from harness.eval_utils import (
    score_prediction, bayes_optimal_assignment_gaussian,
)

scores = score_prediction(predicted_labels, true_labels)
# {'ari': 0.73, 'nmi': 0.81, 'recovery_rate': 0.91, ...}
```

**Crucial caveat:** for heavy-tailed and overlapping families, the Bayes
oracle itself doesn't reach ARI 1.0. Reporting "ARI vs generative labels"
without normalizing against the oracle penalizes good algorithms unfairly.
Always also report `ARI(your_pred) / ARI(oracle)` for the families where
the oracle is available.

## Running the smoke tests

```bash
python -m tests.test_harness
```

Should complete in < 30s and print `ALL TESTS PASSED`. Validates:
- every family generates correctly
- determinism: same seed → identical bytes
- shard parameter consistency (cluster 0 has the same mean across shards)
- end-to-end pipeline write/read
- resumability
- evaluation metric correctness
- Bayes oracle achieves ARI=1.0 on the easy baseline

## Difficulty validation

```bash
python examples/demo_difficulty.py
```

Runs vanilla Euclidean k-means and spherical k-means against all 16
families at small scale (n=20K, d=128, K=16). Should show a
difficulty spread: `magnitude_confound`, `iso_gaussian_zipf`,
`mixed_curse`, `varying_density` produce sub-0.7 ARI even with the
true K supplied; this confirms the families are not trivially solved.

## Limitations and honest caveats

1. **Bayes-error is not zero for heavy-tailed families.** A perfect
   algorithm cannot reach ARI 1.0 on `student_t_heavy_tail`,
   `mixed_curse`, or `magnitude_confound`. Always normalize.

2. **Per-shard assignments are iid multinomial draws**, not a fixed
   global permutation. Per-cluster counts have O(sqrt(n)) fluctuation.
   For a strict fixed-count contract you'd need a global permutation,
   which costs O(n) memory.

3. **Cluster parameters are recomputed by every worker** rather than
   cached. For families with K=256 and 1024 dims this is ~1 GB of
   parameters, recomputed once per shard. Cheap (<1s); we trade memory
   for parallel-safety.

4. **Subspace overlap is uncontrolled.** `subspace_clusters` samples
   each cluster's subspace independently; their pairwise principal
   angles are random. If you need controlled overlap, edit
   `build_subspace_bank` to use a Givens-rotation construction.

5. **vMF in 1024-D requires kappa >> 100** for the rejection sampler
   to have decent acceptance rate. Below that, generation slows.

6. **No streaming generation API.** Output is written shard-by-shard
   as complete files. Adding a streaming `iter_points()` is ~50 lines
   if you need it for online learners.

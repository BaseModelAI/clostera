# Clostera improvement and experiment roadmap

**Date:** 2026-04-25  
**Target repository:** `BaseModelAI/clostera`  
**Goal:** improve Clostera's single-machine CPU clustering performance and close or exceed the quality gap against FAISS clustering while preserving Clostera's strengths: Rust core, deterministic behavior, Python ergonomics, OPQ/PQ compressed clustering, and out-of-core workflows.

---

## 0. Scope, source notes, and operating assumptions

This roadmap is based on the public GitHub repository state available on 2026-04-25. The execution sandbox could not clone GitHub directly, so the code review was performed through GitHub web/raw views. Treat line-level findings below as a review snapshot; re-check the exact current `main` commit before implementing.

Primary source anchors used for this review:

- Clostera README and source:
  - <https://github.com/BaseModelAI/clostera>
  - <https://github.com/BaseModelAI/clostera/blob/main/src/pq.rs>
  - <https://github.com/BaseModelAI/clostera/blob/main/src/pqkmeans.rs>
  - <https://github.com/BaseModelAI/clostera/blob/main/src/autok.rs>
  - <https://github.com/BaseModelAI/clostera/blob/main/python/clostera/__init__.py>
- FAISS:
  - <https://github.com/facebookresearch/faiss/releases>
  - <https://faiss.ai/cpp_api/struct/structfaiss_1_1ClusteringParameters.html>
  - <https://faiss.ai/cpp_api/struct/structfaiss_1_1Clustering.html>
  - <https://faiss.ai/cpp_api/file/Clustering_8h.html>
  - <https://github.com/facebookresearch/faiss/wiki/Implementation-notes>
  - <https://github.com/facebookresearch/faiss/wiki/Faiss-indexes>
  - <https://github.com/facebookresearch/faiss/wiki/Faiss-building-blocks%3A-clustering%2C-PCA%2C-quantization>
  - <https://arxiv.org/html/2401.08281> for FAISS quantizer/OPQ/additive-quantizer background.
- ScaNN:
  - <https://github.com/google-research/google-research/blob/master/scann/README.md>
  - <https://github.com/google-research/google-research/blob/master/scann/docs/algorithms.md>
  - <https://github.com/google-research/google-research/blob/master/scann/scann/scann_ops/py/scann_builder.py>
  - <https://research.google/blog/announcing-scann-efficient-vector-similarity-search/>
  - <https://research.google/blog/soar-new-algorithms-for-even-faster-vector-search-with-scann/>
  - <https://arxiv.org/abs/1908.10396>
  - <https://arxiv.org/abs/2404.00774>

Terminology:

- `K`: number of final clusters requested by the user.
- `M`: number of PQ subquantizers.
- `Ks`: PQ codebook size per subquantizer, currently usually `256`.
- `D`: raw vector dimension.
- `Ds`: subvector dimension, `D / M`.
- “Compressed objective”: objective measured in PQ-code space using precomputed codeword distances.
- “Exact objective”: original dense-vector k-means objective, usually sum of squared L2 distances or cosine/IP variant on original vectors.

---

## 1. Executive summary

Clostera is already a serious implementation. The README claims a Rust core, Rayon, BLAS/LAPACK dense math, x86 SIMD, Apple Silicon NEON, deterministic benchmarks, out-of-core parquet/memmap workflows, an explicit fastest plain-PQ path, and a default OPQ-backed quality path. The project also exposes auto-`K` selection and records strong deterministic benchmark results on a `10,000,000 x 2048` checkpoint.

The current quality ceiling is constrained by a core design choice: `PqKMeans` optimizes a compressed-code-domain clustering objective, not the exact dense k-means objective that FAISS clustering optimizes. That can be fine when the PQ approximation preserves cluster boundaries, but it can be sub-par when quantization error changes nearest-centroid assignments. The most important quality roadmap item is therefore a **hybrid filter-and-refine clustering mode**: use PQ codes to shortlist candidate centroids, then optionally rescore the top `L` candidates with exact raw-vector distances and update dense centroids from streamed raw data. This borrows the same engineering philosophy as ScaNN’s “score with approximate hashing, then rescore” pipeline while keeping Clostera’s compressed-first speed.

The current performance ceiling is constrained by a few visible hotspots:

1. PQ subspace k-means assignment in `fit_subspace_kmeans` is serial inside each subspace.
2. PQ subspace empty-codeword reseeding sorts all rows every iteration, even though only top empty replacements are needed.
3. `PqKMeans::update_centers` builds label/code histograms sequentially and uses a dense `u32` count tensor of shape `K * M * Ks`, which becomes slow and memory-hostile at high `K`.
4. `PqKMeans::fit` runs a fixed number of iterations without early stopping.
5. Initialization is deterministic farthest-first in PQ space. This is often strong, but it is outlier-sensitive and lacks FAISS-like `nredo`, k-means++, and AFK-MC² options.
6. Full `f32` lookup tables are rebuilt each iteration and may be skipped entirely when they exceed a memory budget, falling back to slower direct assignment instead of using tiled or quantized lookup tables.

The highest-ROI path is:

1. Add a robust FAISS-comparison and profiling harness.
2. Parallelize existing serial hotspots without changing public behavior.
3. Add early stopping, `nredo`, k-means++/AFK-MC² initialization, and spherical/cosine clustering modes.
4. Add tiled/quantized lookup tables and runtime SIMD dispatch.
5. Add hybrid exact refinement/reordering for quality.
6. Explore 4-bit PQ FastScan, residual/additive quantization, ScaNN-inspired anisotropic quantization, and SOAR-style redundant/soft assignments as later-stage experiments.

---

## 2. Current Clostera code audit

### 2.1 What is already strong

Clostera has a good architectural starting point:

- Rust core with Python bindings rather than a Python-heavy implementation.
- Separate encoder and clusterer concepts: `ProductQuantizer`, `PqKMeans`, high-level `Clusterer`, and OPQ variants in Python.
- Plain PQ fastest path and OPQ quality path.
- Rayon parallelism in several hot paths.
- SIMD distance kernels through `src/simd.rs`.
- BLAS/LAPACK-backed rotation/procrustes math through `ndarray-linalg`.
- Code-space lookup tables for fast assignment when memory permits.
- Out-of-core raw-vector paths through parquet/memmap and code spilling.
- Deterministic seeds and benchmark scripts.

These are real assets. The roadmap below should preserve them.

### 2.2 ProductQuantizer (`src/pq.rs`)

#### Observation: parallelism is mostly across subquantizers, not within a subquantizer

`fit_codewords` parallelizes over subquantizers with `into_par_iter`. That is useful when `M` is large. However, each call to `fit_subspace_kmeans` performs the assignment loop serially over rows:

```rust
for (row_idx, row) in data.axis_iter(Axis(0)).enumerate() {
    ...
    for center_idx in 0..self.codebook_size {
        ...
    }
    assignments[row_idx] = best_center;
    errors[row_idx] = best_distance;
}
```

Implication: with small/moderate `M`, large `n`, or expensive subspace distance kernels, training a single subspace can become the bottleneck while other cores are underused. This is especially visible when `M` is inferred near `sqrt(D)` but `n` is huge.

Action: parallelize assignment within each subspace using `par_chunks`, `par_iter_mut`, or a custom row-slice iterator, then use the existing parallel reduction pattern for sums/counts.

#### Observation: full sort for reseeding empty codewords

`fit_subspace_kmeans` builds `farthest = 0..n` and sorts it by error every iteration before updating centers. That is `O(n log n)` even when no codewords are empty.

Action:

- First determine `empty_count`.
- If `empty_count == 0`, skip farthest selection entirely.
- If `empty_count > 0`, use a top-`empty_count` heap or `select_nth_unstable_by` rather than sorting all rows.
- Reuse the tested heap helper already present in `pqkmeans.rs` (`select_farthest_rows`) or move it into a shared utility module.

#### Observation: no subspace k-means early stopping

`fit_subspace_kmeans` runs exactly `self.iterations` iterations. It does not track objective improvement, center movement, or assignment-change rate.

Action: add optional early stopping to PQ codebook training:

- `relative_tolerance: Option<f64>`
- `patience: usize`
- `min_iterations: usize`
- Stop when relative improvement in mean assignment error is below tolerance for `patience` iterations.
- Keep default behavior unchanged initially by setting `relative_tolerance = None` unless explicitly enabled.

#### Observation: OPQ fitting is expensive and not adaptive

`fit_opq_rotation` repeats full codebook training, encoding, decoding, and orthogonal Procrustes for each OPQ iteration. It always uses the full training matrix passed to `fit` and a dense square rotation.

Actions:

- Add `opq_train_rows` / `opq_sample_rows` to bound expensive OPQ fitting.
- Add OPQ early stopping based on reconstruction MSE improvement.
- Add block-diagonal OPQ and/or PCA-truncated OPQ experiments for high-dimensional vectors.
- Record separate profile timings for: codeword fit, encode, decode, Procrustes, rotation application.

#### Observation: encoding is row-parallel but brute-force over codewords

`encode_matrix_into` parallelizes by rows, but inside each row/subspace it scans all `Ks` codewords. This is usually acceptable for `Ks=256`, but for wide `Ds` and big batches a batched GEMM assignment path may outperform scalar/SIMD loops.

Experiment:

- Add a batch assignment kernel for subspace training/encoding based on `||x-c||² = ||x||² + ||c||² - 2 x·c`.
- Use BLAS/GEMM when `batch_rows * Ks * Ds` crosses a threshold.
- Keep the current SIMD path for small `Ds` or cache-resident cases.
- Benchmark by `Ds ∈ {2,4,8,16,32,64}`, `Ks ∈ {16,64,256}`, and batch size.

### 2.3 PqKMeans (`src/pqkmeans.rs`)

#### Observation: fixed-iteration loop with no convergence criterion

`PqKMeans::fit` initializes centers, then loops `for iteration in 0..self.iterations`. It records inertia but does not use it to stop.

Action: add configurable early stopping:

```rust
pub struct EarlyStopConfig {
    pub relative_tolerance: f64,
    pub absolute_tolerance: f64,
    pub patience: usize,
    pub min_iterations: usize,
    pub check_assignments: bool,
}
```

Default rollout strategy:

- Add the config with defaults that preserve current behavior.
- Expose it in low-level Rust/Python APIs.
- After benchmark validation, consider a safe default such as `relative_tolerance=1e-4`, `patience=2`, `min_iterations=5` for high-level `Clusterer`.

Acceptance criteria:

- When disabled, byte-for-byte same labels for deterministic tests.
- When enabled, no quality regression above `0.1%` compressed inertia on deterministic suites unless user opts into aggressive stopping.
- At least one large benchmark should show material iteration reduction.

#### Observation: deterministic farthest-first initialization is outlier-sensitive and partly serial

`initialize_centers` chooses one random first row, then repeatedly chooses the row with maximum current minimum distance. Updating distances is parallel, but the max scan uses a serial iterator. More importantly, greedy farthest-first is often robust for spread but can overselect outliers.

Actions:

- Parallelize the max reduction immediately.
- Add initialization enum:

```rust
pub enum InitMethod {
    FarthestFirst,
    KMeansPlusPlus,
    AfkMc2 { chain_length: usize },
    Random,
    PcaQuantile,          // for raw/subspace codebook training
    WarmStart(Array2<u8>),
}
```

- Add `nredo`, run restarts in parallel, and choose the best result by compressed inertia plus optional exact-sample objective.
- Implement k-means++ and AFK-MC² in PQ code space using existing codeword-distance LUTs.
- Add trimmed farthest-first variant that ignores the top `outlier_quantile` of current distances or samples among the top percentile instead of taking the absolute farthest point.

Why this matters: FAISS clustering has long exposed `nredo`, spherical clustering, min/max points per centroid, and related clustering controls. Recent FAISS releases also added k-means++ and AFK-MC² centroid initialization plus early stopping. Clostera should match these options.

#### Observation: dense lookup tables are all-or-nothing

`build_lookup_tables` allocates `M * Ks * K * sizeof(f32)` bytes. If the allocation would exceed `lookup_table_bytes`, `assign_codes` falls back to direct assignment.

Problems:

- For high `K`, this table can exceed memory budgets quickly.
- Falling back to direct assignment can be much slower.
- The table is rebuilt every iteration.
- Full `f32` precision is often unnecessary for candidate ordering.

Actions:

1. **K-tiled lookup assignment**
   - Always use a lookup-table strategy, but tile over clusters when the full table does not fit.
   - Choose `tile_k` so `M * Ks * tile_k * precision_bytes` fits L2/L3/cache budget.
   - For each row, keep current best across tiles.
   - Add `top_l` mode for later exact refinement.

2. **Quantized lookup precision**
   - Add `LookupPrecision::{F32, F16, I16, U8}`.
   - Per tile/subspace or per tile global affine quantization:
     - `q = round((value - min) / scale)`
     - Accumulate in `i32` or `u32`.
   - Measure label mismatch against `F32` assignment, not just speed.

3. **Incremental table rebuild experiment**
   - Track which cluster-center code rows changed after update.
   - Rebuild only changed cluster columns in the lookup table when using full-table mode.
   - Only keep if benchmarks show a win; memory write bandwidth may dominate.

4. **Alignment and layout audit**
   - Current layout `(subspace * Ks + query_code) * K + cluster` is good for scanning clusters for one row because clusters are contiguous.
   - Ensure allocation is cache-line aligned for SIMD loads.
   - Add a layout abstraction so FastScan/top-`L` variants can change layout without duplicating assignment logic.

#### Observation: `update_centers` builds counts sequentially and densely

Current update logic:

- Build `cluster_sizes` sequentially.
- Allocate dense `counts = vec![0u32; K * M * Ks]`.
- For every row and subspace, increment `counts[cluster, subspace, code]` sequentially.
- Vote over `subspace -> cluster -> query_code`.

This is likely one of the biggest remaining CPU bottlenecks and becomes memory-hostile for large `K`.

Action: replace with a cluster-bucketed, parallel center-update implementation.

Recommended implementation design:

1. **Parallel cluster size count**
   - Use thread-local `Vec<usize>` counts and reduce for moderate `K`.
   - For very large `K`, use `AtomicUsize` or chunk-local sparse counts depending on `K` and memory budget.

2. **Build row buckets by cluster**
   - Prefix-sum `cluster_sizes` into `cluster_offsets`.
   - Allocate `row_indices: Vec<usize>` of length `n`.
   - Scatter row indices into cluster buckets using per-cluster atomic cursors or a two-pass chunked scatter.

3. **Update clusters in parallel**
   - Process clusters with `into_par_iter()`.
   - For each cluster, allocate a local histogram `M * Ks` for that cluster only.
   - For rows assigned to that cluster, count codes by subspace.
   - For each subspace, compute the best center code using the precomputed codeword distance matrix.

Benefits:

- Avoids huge `K * M * Ks` dense global count tensor for large `K`.
- Parallelizes naturally by cluster.
- Keeps per-task working memory bounded at `M * Ks` counts plus `Ks` score buffer.
- Improves cache locality: each cluster update scans only its assigned row ids.

Pseudo-structure:

```rust
fn update_centers_bucketed(...) -> Result<Array2<u8>> {
    let cluster_sizes = parallel_count_labels(labels, k);
    let offsets = prefix_sum(&cluster_sizes);
    let row_indices = scatter_rows_by_cluster(labels, offsets.clone());

    let center_rows: Vec<Vec<u8>> = (0..k).into_par_iter().map(|cluster| {
        if cluster_sizes[cluster] == 0 { return reseed_later_marker(); }
        let rows = &row_indices[offsets[cluster]..offsets[cluster + 1]];
        let mut hist = vec![0u32; m * ks];
        for &row_idx in rows {
            let row = row_slice(codes, row_idx, m);
            for s in 0..m { hist[s * ks + row[s] as usize] += 1; }
        }
        vote_best_codes(&hist, codeword_distances, m, ks)
    }).collect();

    reseed_empty_clusters(...);
    assemble_array(center_rows)
}
```

Acceptance criteria:

- Same results as the current implementation for deterministic tests when no ties differ.
- If ties differ due to parallel order, tie-break deterministically by lowest code index and document it.
- Lower peak memory than the dense count tensor for high `K`.
- Speedup target: `>2x` for update stage on a benchmark where update is at least 25% of total cluster time.

#### Observation: `compute_codeword_distances` is serial and does redundant work

The distance matrix per subspace is symmetric with zero diagonal, but current code computes all pairs serially.

Action:

- Parallelize over subspaces and/or upper-triangular blocks.
- Fill both `[left,right]` and `[right,left]`.
- Use existing `DistanceKernel` for `Ds`.
- This is lower priority than assignment/update, but easy and low risk.

#### Observation: current `u32` counts can overflow in extreme scenarios

`counts` uses `u32`. For huge datasets with highly imbalanced clusters, a single `(cluster, subspace, code)` counter can exceed `u32::MAX`.

Action:

- Use `u64` or `usize` counters for code histograms when `n > u32::MAX` or when an overflow-safe compile feature is enabled.
- For standard runs, `u32` is fine and faster; add explicit checked/saturating behavior rather than silent overflow.

### 2.4 Auto-K (`src/autok.rs`)

#### Observation: candidates are evaluated serially

`analyze_k_candidates` samples codes once, computes codeword distances once, then loops over candidate `K` values and runs `PqKMeans` for each candidate. This is easy to parallelize across candidate `K` values.

Action:

- Use `candidate_ks.par_iter().enumerate()`.
- Share `Arc<[f32]>` codeword distances.
- Add a concurrency limit if memory budget would be exceeded by parallel candidates.

#### Observation: metrics are compressed-space only

Auto-K currently scores candidates using PQ-code distances. The README benchmark reports that `centroid_silhouette` performs well on committed deterministic sweeps, while BIC performs poorly. This is plausible: compressed objectives can distort density and likelihood assumptions.

Actions:

- Add optional exact-sample metrics when raw vectors are available:
  - exact inertia on sampled raw vectors;
  - exact silhouette approximation on sampled raw vectors;
  - stability across subsamples/seeds;
  - gap statistic or null-reference inertia ratio;
  - cluster-size entropy / minimum-size penalty.
- Keep compressed metrics for out-of-core and codes-only use, but surface warnings when methods disagree strongly.
- Add `auto_k_repeats` and select `K` by stability-adjusted score rather than a single run.

#### Observation: uniform sample of 16,384 rows may miss rare clusters

Uniform sampling is simple but can miss small clusters, especially for imbalanced data.

Actions:

- Add reservoir sampling for streaming sources.
- Add code-diversity sampling: sample by PQ-code hash buckets to increase coverage of rare code regions.
- Add stratified sampling if the input includes metadata or pre-buckets.
- Record sample coverage diagnostics: number of unique PQ rows, code entropy per subquantizer, estimated rare-bucket mass.

---

## 3. Lessons from recent FAISS engineering

### 3.1 Relevant FAISS capabilities and recent changes

FAISS clustering exposes important controls that Clostera should match:

- `niter`: iteration budget.
- `nredo`: run multiple restarts and keep the best objective.
- `spherical`: normalize centroids after each iteration for inner-product/cosine clustering.
- `update_index`: retrain the assignment index after each iteration.
- `min_points_per_centroid` and `max_points_per_centroid`: guard and subsample training size.
- `train_encoded`: train from encoded vectors with a codec.
- Progressive-dimension clustering: train in low dimensions first, then progressively increase to full dimension, typically after PCA.

Recent FAISS releases are also highly relevant:

- k-means++ and AFK-MC² centroid initialization.
- Early stopping for k-means clustering.
- Runtime/dynamic SIMD dispatch for distance code paths.
- ARM SVE support for distance functions.
- ScalarQuantizer SIMD specialization split into per-SIMD translation units with dynamic dispatch.
- IVFPQ/RaBitQ/FastScan scanner improvements and SIMD/block-layout work.
- 4-bit PQ FastScan implementation notes: keep short lookup tables in registers and use quantized LUT entries to reduce memory bottlenecks.
- Hadamard transform support as an index transformation in IVF pipelines.
- Intel SVS and LeanVec additions are mostly ANN-index focused, but reinforce the theme: modern FAISS is aggressively modularizing distance/scanner backends and adding task-specific compressed representations.

### 3.2 FAISS-to-Clostera mapping

| FAISS lesson | Why it matters | Clostera action |
|---|---:|---|
| Early stopping for k-means | Avoid wasted iterations after convergence. | Add early stopping to `PqKMeans`, `fit_subspace_kmeans`, and OPQ. |
| `nredo` restarts | Initialization variance can dominate clustering quality. | Add parallel restarts and choose best compressed plus optional exact-sample objective. |
| k-means++ / AFK-MC² | Better quality-speed tradeoff than pure farthest-first on large data. | Implement `InitMethod::KMeansPlusPlus` and `InitMethod::AfkMc2`. |
| Spherical k-means | Embedding clustering is often cosine/IP, not raw L2. | Add `Metric::{SquaredL2, Cosine, InnerProduct}` and centroid normalization. |
| Progressive-dim clustering | Stabilizes high-dimensional clustering and can accelerate early iterations. | Add PCA/progressive-dimension initialization/refinement for hybrid dense mode and OPQ. |
| Train from encoded vectors | Clostera already clusters encoded PQ codes. | Improve encoded-vector objective and expose exact-refine mode when raw vectors are available. |
| FastScan/PQ4 | Memory bandwidth dominates table lookup; short quantized LUTs fit registers. | Add 4-bit PQ mode and quantized/tiled lookup tables. |
| Dynamic SIMD dispatch | One binary should use the best CPU path at runtime. | Add runtime dispatch for assignment, LUT scan, codeword distance, and score accumulation kernels. |
| Result handlers | Separate scoring from top-1/top-L/range selection. | Add assignment result-handler abstraction to support top-1 and top-L exact refinement. |

---

## 4. Lessons from ScaNN to adapt carefully

ScaNN is not a clustering library, but several of its engineering ideas transfer directly.

### 4.1 Approximate score, then rescore

ScaNN’s documented pipeline recommends approximate hashing (AH) followed by rescoring/reordering for most non-trivial datasets. This is a filter-and-refine design: use compressed/approximate math to produce candidates, then use more accurate scoring on a small candidate set.

Clostera translation:

- In `PqKMeans`, approximate assignment currently returns only the best compressed cluster.
- Add an assignment mode that returns top `L` candidate clusters per vector.
- If raw vectors are available, rescore only those `L` candidate clusters using exact dense distances to dense centroids.
- Update dense centroids from raw vectors, then re-encode centroid approximations for the next PQ-shortlist iteration.

This is the most important quality improvement because it directly attacks the compressed-objective mismatch with FAISS dense clustering.

### 4.2 Task-aware quantization beats pure reconstruction loss

ScaNN’s anisotropic vector quantization penalizes residual components differently to better preserve high inner products. The general lesson is not “use AVQ exactly for k-means”; it is: **optimize the quantizer for the downstream ranking/assignment task, not only reconstruction MSE**.

Clostera translation:

- Add metric-aware PQ/OPQ training for cosine/IP workloads.
- Add an assignment-preservation metric: for a raw-vector sample and a set of centroids, measure whether PQ scoring returns the same nearest centroid or whether the true centroid is in top `L`.
- Add a quantizer refinement experiment that upweights boundary points where the margin between the best and second-best exact centroid is small.
- Use reconstruction MSE only as one diagnostic; optimize top-`L` centroid recall and final exact clustering objective.

### 4.3 SOAR-style redundancy

SOAR introduces low-overhead redundancy to reduce correlated failures in ScaNN’s partitioning. For Clostera, the analogous failure mode is assignment error near cluster boundaries: a point whose true nearest dense centroid is missed by compressed scoring.

Clostera translation experiments:

1. **Top-2/top-4 soft assignment during updates**
   - Use compressed top `r` candidates.
   - Weight candidate contributions by distance margin or softmax temperature.
   - Produce hard labels only at the end.

2. **Boundary-aware secondary assignment**
   - Track points whose compressed best/second-best margin is small.
   - Let these points contribute weakly to the second centroid during early iterations.
   - Anneal to hard assignments.

3. **Orthogonality-inspired secondary center choice**
   - For hybrid dense mode, when a point has a secondary assignment, prefer a secondary centroid whose residual direction compensates for the primary residual rather than one that is merely nearby in the same error direction.
   - This is experimental; gate behind a feature flag and judge by exact objective and label stability.

### 4.4 Quantized brute force for memory-bound stages

ScaNN documents 8-bit quantized brute force as useful when memory bandwidth dominates. Clostera’s full `f32` LUT scans and dense-centroid exact refinement can become memory-bound.

Clostera translation:

- Add `u8`/`i16` quantized lookup tables with per-tile scales.
- For hybrid exact refinement, evaluate `bf16`, `f16`, or int8 dense-centroid storage for rescoring if exact `f32` rescoring is memory-bound.
- Always measure assignment mismatch versus `f32`; do not assume quantization is harmless.

---

## 5. Proposed public API additions

Add low-level options first. Keep high-level defaults stable until benchmarks prove the new choices.

### 5.1 Rust config types

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    SquaredL2,
    Cosine,
    InnerProduct,
}

#[derive(Clone, Debug)]
pub enum InitMethod {
    FarthestFirst,
    KMeansPlusPlus,
    AfkMc2 { chain_length: usize },
    Random,
    WarmStart,
}

#[derive(Clone, Copy, Debug)]
pub struct EarlyStopConfig {
    pub enabled: bool,
    pub relative_tolerance: f64,
    pub absolute_tolerance: f64,
    pub patience: usize,
    pub min_iterations: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookupPrecision {
    F32,
    F16,
    I16,
    U8,
}

#[derive(Clone, Debug)]
pub enum AssignmentMode {
    Direct,
    FullLookup { precision: LookupPrecision },
    TiledLookup { precision: LookupPrecision, tile_k: Option<usize> },
    Auto,
}

#[derive(Clone, Debug)]
pub struct RefinementConfig {
    pub enabled: bool,
    pub top_l: usize,
    pub update_dense_centroids: bool,
    pub rescore_metric: Metric,
    pub rescore_batch_rows: usize,
}
```

### 5.2 Python high-level options

For `Clusterer`, `PQKMeans`, and `OPQMeans` expose:

- `metric="l2" | "cosine" | "ip"`
- `init="farthest_first" | "kmeans++" | "afk_mc2" | "random"`
- `nredo=1`
- `early_stopping=False | dict`
- `lookup_precision="f32" | "f16" | "i16" | "u8" | "auto"`
- `assignment_mode="auto" | "full_lookup" | "tiled_lookup" | "direct"`
- `refine_exact_top_l=0` where `0` disables exact refinement
- `auto_k_repeats=1`
- `auto_k_exact_sample_rows=0`
- `opq_train_rows=None`

Compatibility rule: current defaults must preserve current behavior until a benchmarked release intentionally changes defaults.

---

## 6. Benchmark and profiling harness

Do not start by optimizing blindly. Build a reproducible comparison harness first.

### 6.1 New scripts

Add:

```text
scripts/benchmark_faiss_clustering.py
scripts/benchmark_clostera_ablation.py
scripts/profile_clostera_core.py
scripts/plot_improvement_matrix.py
benchmarks/configs/faiss_comparison.yaml
benchmarks/configs/ablation_matrix.yaml
```

### 6.2 FAISS comparison modes

Compare these modes on the same input, seeds, `K`, and iteration budgets:

1. `faiss.Kmeans` CPU exact dense L2.
2. `faiss.Kmeans(..., spherical=True)` for normalized/cosine datasets.
3. Clostera current fastest plain PQ.
4. Clostera current OPQ quality path.
5. Clostera with new early stopping only.
6. Clostera with new initialization/restars.
7. Clostera with tiled/quantized LUT.
8. Clostera hybrid exact-refine top-`L` for `L ∈ {2,4,8,16}`.

Keep GPU FAISS out of headline CPU comparisons unless explicitly labeled.

### 6.3 Datasets

Use deterministic synthetic and real embedding datasets.

Synthetic:

- Isotropic Gaussian blobs.
- Anisotropic Gaussian blobs.
- High-dimensional correlated blocks.
- Unequal cluster sizes / power-law mixture weights.
- Cluster overlap sweep.
- Rare cluster sweep.
- Unit-normalized cosine clusters.
- Outlier-contaminated clusters.

Real or standard embeddings:

- SIFT/GIST/Deep-style public ANN benchmark vectors if licensing and download are acceptable.
- Sentence/text embeddings from a reproducible model snapshot.
- Vision embeddings such as DINO/CLIP-style public vectors if available.
- A small committed toy dataset for CI.

### 6.4 Metrics

Performance:

- total fit time;
- encode time;
- clustering time;
- per-iteration assignment/update/init time;
- peak RSS;
- lookup table bytes;
- memory bandwidth if `perf` is available;
- branch/cache-miss counters if `perf` is available;
- labels/sec and distance-lookups/sec.

Quality:

- exact dense inertia/SSE on full data when feasible;
- exact dense inertia on a fixed sample otherwise;
- compressed inertia;
- ARI/NMI/AMI when ground truth exists;
- purity when ground truth exists;
- silhouette approximation on raw vectors and compressed codes;
- cluster-size distribution: min, max, Gini/entropy;
- empty-cluster count and reseed count;
- assignment agreement with FAISS dense labels;
- top-`L` centroid recall: whether FAISS nearest dense centroid is in Clostera compressed top `L`;
- reconstruction MSE for PQ/OPQ, but never use it as the only quality metric.

### 6.5 Profile extensions

Current `CLOSTERA_PROFILE_CLUSTER` is a good start. Extend profiling to include:

For PQ training:

- subspace assignment time;
- subspace update/reduction time;
- empty reseed selection time;
- objective computation time;
- OPQ codebook-fit time;
- OPQ encode/decode time;
- OPQ Procrustes time;
- rotation apply time.

For PQ-k-means:

- initialization max-scan time;
- initialization distance-update time;
- lookup build time;
- lookup evaluation time;
- direct assignment time;
- top-`L` assignment time;
- update cluster-size count time;
- bucket scatter time;
- center vote time;
- reseed time;
- exact refinement time;
- dense centroid update time.

Output machine-readable JSON lines in addition to `eprintln!`.

---

## 7. Implementation roadmap

### Phase 0 — Reproduction, measurement, and guardrails

**Goal:** make every later optimization measurable and reversible.

Tasks:

1. Pin a benchmark environment.
   - Record CPU model, SIMD feature flags, RAM, OS, BLAS backend, BLAS thread count, Rayon thread count, Rust version, Python version, FAISS version.
   - Add a benchmark JSON header with all environment metadata.

2. Add FAISS comparison script.
   - Use the same generated arrays and seeds for FAISS and Clostera.
   - Run multiple seeds for stochastic methods.
   - Emit JSON and plots.

3. Add deterministic regression tests.
   - Small arrays where labels/centers are fixed under current defaults.
   - Tests for no NaNs, shape validation, empty cluster reseeding, and deterministic tie-breaking.

4. Add objective calculators.
   - `compressed_inertia(codes, centers, codeword_distances)`.
   - `exact_inertia(data, labels, dense_centroids)`.
   - `assignment_agreement(labels_a, labels_b)` with permutation alignment for cluster IDs.

5. Add profiling JSON output.

Exit criteria:

- A single command produces a benchmark report comparing current Clostera against FAISS exact CPU clustering across at least three datasets.
- The report makes clear whether a gap is due to encode/quantization error, compressed clustering iterations, initialization, or exact-objective mismatch.

### Phase 1 — Safe performance wins without algorithmic behavior changes

**Goal:** speed up current behavior with minimal quality risk.

Tasks:

1. Parallelize `fit_subspace_kmeans` assignment.
   - Keep deterministic tie-breaking: first lowest-distance center; on ties choose lowest index.
   - Keep output numerically identical or document tie-only differences.

2. Replace full sort for empty-codeword reseeding.
   - Skip farthest selection when no empties.
   - Use top-`m` heap or `select_nth_unstable_by` when empties exist.

3. Parallelize `compute_codeword_distances`.
   - Exploit symmetry.
   - Add tests for exact equality within tolerance.

4. Parallelize farthest-first max reduction.
   - Use deterministic total ordering: distance first, then row index.

5. Add optional early stopping but leave disabled by default.

6. Add cluster-bucketed `update_centers` behind an internal feature flag.
   - First implement as `update_centers_bucketed` and compare against current update on tests.
   - Once validated, make it the default for large `K` or when `K*M*Ks` exceeds a threshold.

Exit criteria:

- Current public defaults produce equivalent quality.
- At least two benchmark profiles show measurable speedup.
- Peak memory is not worse.

### Phase 2 — Initialization, restarts, metrics, and auto-K quality

**Goal:** reduce quality variance and match FAISS clustering controls.

Tasks:

1. Add `InitMethod` to `PqKMeans`.
   - Implement `FarthestFirst` as current behavior.
   - Add `KMeansPlusPlus` in PQ code space.
   - Add `AfkMc2` in PQ code space.
   - Add random baseline for ablations.

2. Add `nredo`.
   - Run restarts in parallel.
   - Select best by compressed inertia.
   - If raw sample is available, optionally select by exact-sample objective.

3. Add spherical/cosine mode.
   - Normalize raw vectors in high-level path when `metric="cosine"`.
   - Normalize dense centroids after each update in hybrid mode.
   - Add IP/cosine codeword distance or score tables.

4. Improve auto-K.
   - Parallelize candidate evaluation.
   - Add stability over `auto_k_repeats`.
   - Add exact-sample metrics when raw vectors are available.
   - Add code-diversity sampling.

5. Add exact-sample objective reporting to all fits when requested.

Exit criteria:

- On at least five deterministic datasets, `nredo + kmeans++/AFK-MC²` improves or matches current quality.
- `auto_k` should report metric disagreement rather than silently trusting one metric.
- Spherical mode should improve cosine-normalized datasets versus raw L2 mode.

### Phase 3 — Lookup-table architecture, quantization, and SIMD dispatch

**Goal:** remove lookup memory cliffs and make scanner kernels hardware-adaptive.

Tasks:

1. Implement K-tiled lookup assignment.
   - This should replace the current all-or-direct memory cliff.
   - Add auto tile-size selection from `lookup_table_bytes` and cache hints.

2. Implement top-`L` result handlers.
   - `Top1Handler` for current clustering.
   - `TopLHandler` for exact refinement.
   - Keep allocation low; for small `L`, use fixed-size arrays rather than heap.

3. Implement lookup precision variants.
   - Start with `F16` using the `half` crate or equivalent.
   - Then `I16` and `U8` with affine scales.
   - Report assignment mismatch and objective delta versus `F32`.

4. Add runtime SIMD dispatch.
   - x86: scalar, SSE2, AVX2, AVX512 where available.
   - ARM: NEON; investigate SVE separately.
   - Dispatch once at model construction or first call, not inside inner loops.
   - Keep unsafe code isolated and tested against scalar references.

5. Add optional 4-bit PQ mode.
   - `codebook_size=16`, `nbits=4`.
   - Pack two codes per byte.
   - Implement PQ4 distance tables and register-resident scan kernels inspired by FAISS FastScan.
   - Compare speed/quality against `Ks=256` and against `Ks=16` unpacked.

Exit criteria:

- Tiled lookup never falls back to direct assignment solely because full lookup exceeds memory.
- Quantized lookup has configurable accuracy-speed tradeoff with measured mismatch.
- SIMD dispatch tests pass on at least scalar and one hardware-accelerated path in CI.

### Phase 4 — Hybrid exact refinement / ScaNN-style reorder for quality

**Goal:** close the dense FAISS quality gap while preserving compressed-speed advantages.

New mode: `refine_exact_top_l > 0`.

Algorithm sketch:

1. Train PQ/OPQ encoder as usual.
2. Initialize dense centroids using one of:
   - raw rows corresponding to selected PQ centers;
   - FAISS-like k-means++ on a raw sample;
   - decoded PQ centers as fallback when raw data is unavailable.
3. Encode dense centroids into PQ-center codes for fast candidate search.
4. For each iteration:
   - compressed PQ assignment returns top `L` candidate centroids per row;
   - exact refinement computes dense distance from the raw vector to only those `L` dense centroids;
   - assign the best exact candidate;
   - update dense centroids from raw vectors by streaming sums/counts;
   - normalize centroids if `metric="cosine"`;
   - encode dense centroids back to PQ code rows for next iteration;
   - record exact-sample and compressed objectives.

Raw-data handling:

- For in-memory `ndarray`, process row chunks directly.
- For `numpy.memmap`, stream chunks.
- For parquet, stream record batches.
- If only PQ codes are available, refuse exact refinement with a clear error or fall back to decoded approximate refinement.

Implementation details:

- Add a `RawVectorSource` trait in Rust or a Python-mediated chunk interface if pure Rust parquet integration is too much for the first pass.
- Maintain `dense_centroids: Array2<f32>` and `pq_centers: Array2<u8>`.
- Use BLAS/GEMM for exact top-`L` rescoring when batching makes it beneficial.
- Add dense centroid update with thread-local sums reduced by cluster.
- Support `top_l=1` as a sanity mode equivalent to compressed hard assignment followed by exact distance reporting.

Metrics:

- top-`L` recall of FAISS nearest centroid under compressed scoring;
- exact objective gap versus FAISS;
- assignment agreement with FAISS after cluster-label alignment;
- time overhead versus pure Clostera;
- memory overhead.

Exit criteria:

- On datasets where current Clostera is sub-par to FAISS, top-`L` refinement should reduce the exact objective gap materially.
- The report should identify the smallest `L` that captures most of the quality gain.
- If `L=4` or `L=8` closes most of the gap, expose it as a recommended quality mode.

### Phase 5 — Quantizer quality experiments

**Goal:** improve the compressed representation itself when exact refinement is unavailable or too expensive.

Experiments:

1. **Metric-aware OPQ/PQ**
   - For cosine/IP data, train quantizers to preserve dot-product ranking rather than only L2 reconstruction.
   - Add AVQ-inspired residual weighting: penalize residual components parallel to the original vector more strongly for IP/cosine modes.

2. **Boundary-aware quantizer refinement**
   - After an initial clustering pass, identify sample points near centroid decision boundaries.
   - Refine PQ/OPQ codebooks to preserve nearest-centroid identity or top-`L` centroid inclusion for those points.

3. **Residual quantization quality path**
   - Implement a simple residual quantizer after PQ or as an alternative encoding path.
   - Start with small beam size.
   - Compare MSE, top-`L` centroid recall, and final clustering quality.

4. **Additive quantization / LSQ-inspired local search**
   - Treat as research mode only.
   - Use a small sample first; implementation complexity is higher.

5. **Hadamard / randomized orthogonal preprocessing**
   - Add a fast orthogonal transform option before PQ/OPQ.
   - Compare against learned OPQ for speed/quality tradeoff.

Exit criteria:

- Keep only quantizer variants that improve assignment preservation or exact objective, not just reconstruction MSE.
- Each new quantizer must have encode/decode tests and memory-budget accounting.

### Phase 6 — Out-of-core and billion-scale hardening

**Goal:** keep new quality modes usable when raw vectors do not fit in RAM.

Tasks:

1. Move more streaming loops into Rust.
   - Avoid Python-level per-batch overhead where possible.
   - Consider Arrow/parquet integration behind an optional feature.

2. Add streaming dense-centroid update.
   - For hybrid exact refinement, update dense centroids from chunks.
   - Spill labels/distances to memmap when needed.

3. Add memory planner.
   - Given `n, D, M, Ks, K, L, precision, max_ram_bytes`, estimate memory before fitting.
   - Choose lookup tiling, label storage, and temporary buffers automatically.

4. Add progress and checkpointing.
   - Save encoder, current centers, labels, and iteration stats after each iteration for long runs.
   - Allow resume after interruption.

5. Add large-scale stress tests.
   - Synthetic runs with `n >= 100M` codes without requiring raw vectors.
   - Validate no `usize`/`u32` overflow.

Exit criteria:

- New modes degrade gracefully under memory budgets.
- No hidden full-matrix materialization in exact-refinement out-of-core mode.

---

## 8. Detailed experiments and expected outcomes

### Experiment A — Parallel PQ subspace assignment

Hypothesis: serial row assignment inside `fit_subspace_kmeans` is a bottleneck during PQ/OPQ training.

Implementation:

- Replace row loop with parallel row assignment.
- Keep assignments/errors arrays separately mutable using zipped parallel iterators.
- Preserve deterministic tie-breaking.

Benchmark matrix:

- `n ∈ {100k, 1M, 10M sample}`
- `D ∈ {128, 768, 2048}`
- `M ∈ {8, 16, 32, 64}`
- `Ks ∈ {16, 64, 256}`

Success:

- Speedup in PQ fit stage.
- No quality regression.

### Experiment B — Bucketed center update

Hypothesis: sequential histogram construction in `update_centers` is a major clustering bottleneck and dense counts are memory-hostile for large `K`.

Implementation:

- Add bucketed update as described in Phase 1.
- Add a runtime strategy selector:

```rust
if k * m * ks <= dense_threshold && memory_ok {
    update_centers_dense_parallel(...)
} else {
    update_centers_bucketed(...)
}
```

Success:

- Faster update stage.
- Lower peak memory for large `K`.
- Same compressed inertia within tie tolerance.

### Experiment C — Early stopping

Hypothesis: many datasets converge before the fixed iteration budget.

Implementation:

- Add early stop to PQ subspace k-means and `PqKMeans`.
- Record stopped iteration and reason.

Success:

- Reduces runtime on easy datasets.
- Does not change default unless explicitly enabled.

### Experiment D — Initialization ablation

Hypothesis: current farthest-first is sometimes sub-par due to outliers or compressed distance artifacts.

Implementation:

- Add k-means++, AFK-MC², random, trimmed farthest-first.
- Add `nredo` and exact-sample selection.

Success:

- At least one new initializer improves mean exact objective across difficult datasets.
- Current farthest-first remains available.

### Experiment E — Top-`L` exact refinement

Hypothesis: most quality gap to FAISS comes from compressed assignment errors; exact rescoring of a small candidate set fixes most errors.

Implementation:

- Add top-`L` result handler.
- Maintain dense centroids and streamed raw-vector updates.
- Benchmark `L ∈ {2,4,8,16}`.

Success:

- Exact objective approaches FAISS dense k-means at much lower assignment cost than full dense `n*K*D` search.
- Compressed top-`L` recall explains quality results.

### Experiment F — Tiled and quantized lookup

Hypothesis: full `f32` lookup tables cause memory cliffs; tiled/quantized LUTs can make large `K` assignment faster and more predictable.

Implementation:

- Add tiled lookup for all `K`.
- Add `F16`, `I16`, `U8` LUT precision.

Success:

- No direct fallback solely due to memory budget.
- Quantized LUTs offer speed or memory wins with measured assignment mismatch.

### Experiment G — 4-bit PQ FastScan mode

Hypothesis: for high-throughput clustering, `Ks=16` with packed 4-bit codes and register-resident LUTs can outperform `Ks=256` while preserving enough assignment quality for some datasets.

Implementation:

- Add `nbits=4` encoder path.
- Pack two codes per byte.
- Implement architecture-specific FastScan kernels.

Success:

- Clear speed win on memory-bound assignment workloads.
- Document quality tradeoff; do not make default unless quality is acceptable.

### Experiment H — Metric-aware/cosine mode

Hypothesis: embedding clustering quality suffers when normalized/cosine data is treated as raw L2 without centroid normalization.

Implementation:

- Add metric enum and spherical centroid updates.
- Add IP/cosine distance tables for PQ code space.
- Add AVQ-inspired quantizer training experiment for IP/cosine.

Success:

- Better quality on normalized text/image embeddings.
- Comparable or better agreement with FAISS spherical k-means.

---

## 9. Engineering standards for the coding agent

### 9.1 Guardrails

- Do not change high-level defaults until an ablation report proves the new behavior is better.
- Every optimization must have:
  - scalar/reference implementation or existing old implementation comparison;
  - deterministic tests;
  - benchmark before/after;
  - memory accounting;
  - clear rollback path.
- Avoid unsafe Rust unless the unsafe block is isolated in `simd.rs` or a dedicated kernel module and has scalar equivalence tests.
- Preserve deterministic seeds. Parallel reductions must have deterministic tie-breaking.
- Do not optimize only synthetic data. Include real embedding datasets.
- Do not use reconstruction MSE as a proxy for clustering quality without measuring assignment quality and exact objective.
- Do not compare CPU Clostera to GPU FAISS in headline charts unless explicitly labeled.

### 9.2 Suggested module refactor

Add modules:

```text
src/config.rs               // Metric, InitMethod, EarlyStopConfig, LookupPrecision
src/assignment.rs           // direct/full/tiled/topL assignment abstractions
src/result_handlers.rs      // top-1, top-L, maybe range later
src/update.rs               // dense and bucketed center updates
src/init.rs                 // farthest, kmeans++, AFK-MC2, random
src/metrics.rs              // compressed/exact objective helpers
src/profile.rs              // structured JSON profiling
src/quant_lut.rs            // f16/i16/u8 LUT conversion and scales
src/hybrid.rs               // exact-refine clustering mode
```

Keep current public types re-exporting the new internals so external users are not forced to rewrite code.

### 9.3 Test plan

Unit tests:

- Distance table symmetry and diagonal zero.
- `select_farthest_rows` tie behavior.
- Top-`L` handler matches full sort on random small cases.
- Tiled lookup equals full lookup for `F32`.
- Quantized lookup reports bounded mismatch on controlled cases.
- Bucketed update equals dense update on small matrices.
- k-means++ probabilities are sane and deterministic under seed.
- Early stopping stops only when expected on toy cases.
- Cosine/spherical centroids remain normalized.

Property tests:

- Random small code matrices: direct assignment equals lookup assignment.
- Random small labels: bucketed update equals dense update.
- Random metric configurations do not panic on valid shapes.

Integration tests:

- Current README/simple workflows still run.
- Out-of-core memmap/parquet workflows still run.
- Auto-K returns stable result on committed deterministic toy data.

Benchmark tests:

- `cargo bench --bench core_bench`
- Python benchmark scripts with JSON output.
- A small CI benchmark can detect catastrophic slowdowns; full benchmarks should run outside normal CI.

### 9.4 Documentation requirements

For every new mode, document:

- what it optimizes;
- when to use it;
- memory implications;
- whether it requires raw vectors;
- deterministic behavior;
- expected speed/quality tradeoff.

Add a “Choosing a mode” table:

| User goal | Recommended mode |
|---|---|
| Maximum throughput, known robust clusters | `fastest=True`, current plain PQ, maybe 4-bit after validation |
| Best quality with raw vectors available | OPQ + `refine_exact_top_l=4/8` |
| Cosine/text embeddings | `metric="cosine"`, spherical, optional AVQ experiment |
| Unknown K | auto-K with stability repeats and exact sample if raw data available |
| Very large K under memory limit | tiled lookup + quantized LUT |
| Codes-only workflow | improved PQKMeans with `nredo`, better init, early stopping |

---

## 10. Prioritized backlog

### P0 — Must do first

1. FAISS comparison harness.
2. Structured profiling JSON.
3. Deterministic tests for current behavior.
4. Exact and compressed objective calculators.

### P1 — High confidence performance wins

1. Parallel PQ subspace assignment.
2. Skip full sort for empty PQ codeword reseeding.
3. Parallel/bucketed `update_centers`.
4. Parallel max scan in initialization.
5. Parallel/symmetric codeword distance matrix.
6. Optional early stopping.

### P2 — High confidence quality wins

1. `nredo` restarts.
2. k-means++ and AFK-MC² initialization.
3. Spherical/cosine mode.
4. Auto-K stability and exact-sample metrics.
5. Exact-sample objective selection for restarts.

### P3 — Large performance architecture

1. K-tiled lookup tables.
2. Quantized LUT precision.
3. Runtime SIMD dispatch.
4. Top-`L` result handlers.
5. 4-bit PQ FastScan mode.

### P4 — Largest quality upside

1. Hybrid exact-refine mode.
2. Streaming dense centroid update.
3. Top-`L` candidate recall diagnostics.
4. Dense/PQ centroid synchronization.

### P5 — Research/advanced

1. AVQ-inspired metric-aware quantizer.
2. Boundary-aware quantizer refinement.
3. SOAR-style redundant assignments.
4. Residual/additive quantization quality modes.
5. Progressive-dimensional clustering.
6. Hadamard/randomized orthogonal preprocessing.

---

## 11. Expected strategic outcome

After Phases 1–3, Clostera should become faster and more predictable at its current compressed clustering objective. The most likely speed wins are the bucketed center update, parallel PQ training assignment, early stopping, and lookup-table tiling.

After Phase 4, Clostera should have a credible answer to FAISS dense clustering quality: not by pretending compressed PQ k-means is the same objective, but by using compressed assignment as a candidate generator and exact dense scoring as a refinement step. That is the key conceptual bridge from “similar or sub-par results compared to FAISS clustering” to a configurable speed-quality frontier.

The final product should expose three clearly differentiated modes:

1. **Fast compressed mode:** current Clostera idea, faster and more scalable.
2. **Quality compressed mode:** better initialization, restarts, OPQ, metric-aware quantization, improved auto-K.
3. **Hybrid refine mode:** ScaNN-style filter-and-refine for FAISS-like quality with substantially less dense assignment work.


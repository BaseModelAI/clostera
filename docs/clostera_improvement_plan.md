# Clostera FAISS-Gap Improvement Plan

## Summary

Current Clostera originally clustered PQ codes with PQ-coded centroids, optimizing a compressed SDC-style objective. That explained why FAISS could be both faster and more accurate on real datasets. The first correction is now implemented and benchmarkable: dense-centroid ADC, hybrid exact top-L refinement, PQ4 packed-code variants, and first AVX2/AVX-512/NEON FastScan-style kernels are present. The next correction from `CLOSTERA_RESEARCH_SUPPLEMENT.md` is that the largest remaining wins are memory-hierarchy and dataflow changes, not isolated SIMD rewrites.

This phase benchmarks only Clostera variants on `szymon3`; FAISS and sklearn are not rerun. Existing hardening FAISS results remain fixed target rows for later comparison.

## Key Changes

- Add a Rust dense-centroid clustering path: dataset remains PQ encoded, centroids are kept as `f32`, assignment uses ADC lookup tables, and centroid updates use decoded or raw vector sums instead of PQ-code voting.
- Add a Rust dense exact KMeans backend for small-`K`, moderate-`N` raw-vector workloads. L2 assignment uses `||x||^2 + ||c||^2 - 2 x.c`, cosine uses normalized vectors plus max dot product, and center updates use thread-local reductions to avoid false sharing.
- Add a Rust hybrid refinement path for the high-level quality mode: compressed lookup produces top-L centroid candidates, exact dense distance rescoring chooses the winner, and dense centroids are updated from raw vectors.
- Keep `fastest=True` as the optimized compressed-only path; make the default quality path adaptive after benchmarks prove it: dense exact for small `K`, hybrid top-L for larger `K`.
- Add implementation knobs initially as advanced and experimental: `quality_mode`, `refine_exact_top_l`, `init`, `nredo`, `early_stopping`, and `metric`.
- Preserve the lower-level `PQEncoder` / `PQKMeans` codes-only workflow, while exposing `dense_centers_` and `encoded_centers_` for dense and hybrid modes.
- Add AVX-512 runtime dispatch on x86 for lookup scan, argmin, scaled add, and distance kernels behind `CLOSTERA_SIMD=auto|scalar|avx2|avx512`; default to `auto` only when microbenchmarks show a win.
- Add safe performance wins before risky FastScan work: parallel PQ subspace assignment, no full-sort empty reseeding, parallel symmetric codeword-distance build, bucketed/parallel center updates, conservative early stopping, K-tiled lookup/top-L assignment, reused hot-path buffers, and chunked parallel writes.
- Treat PQ4/FastScan, AVQ/cosine, SOAR, Extended-RaBitQ, TurboQuant, and PDX/FlashAssign as active frontier lanes. The default API should still stay automatic: users provide vectors, optionally objective and `K`, and Clostera selects the fastest quality-preserving path that benchmarks prove.

## April 2026 Research Supplement Delta

The supplemental review changes the roadmap order:

1. **PDX vertical layout becomes Tier 1.** Add a feature-flagged raw-vector block layout before bound-based pruning. The target block is 64 vectors, with Python/NumPy conversion only at API boundaries.
2. **FlashAssign-style fused distance plus argmin replaces the old GEMM-trick item.** Current PQ and PQKMeans assignment paths already avoid materializing an `N x K` distance matrix; the remaining work is hand-tiled raw-vector Lloyd/OPQ assignment kernels with AVX2, AVX-512, and NEON backends.
3. **Lightweight coreset sampling replaces plain bounded subsampling in the training plan.** This needs weighted training support to be a true coreset; until weights land, do not claim theoretical coreset guarantees for simple biased samples.
4. **Dimension pruning moves up.** ADSampling/BSA, Tribase angle-triangle pruning, and Panorama-style accretive refinement are Lloyd-assignment accelerators, not just ANN search tricks. Implement after PDX, with lossless Tribase/Panorama preferred over lossy pruning by default.
5. **Cosine is first-class.** The immediate path is normalized-vector clustering through the existing engine; the roadmap target is true spherical k-means plus angle-triangle pruning for cosine workloads.
6. **Extended-RaBitQ replaces the 1-bit-only RaBitQ lane.** The useful default candidate is 4-bit, with 1-bit and 7-bit variants benchmarked. Keep TurboQuant as a separate data-oblivious quantizer lane.
7. **Streaming and drift handling become product work.** CoDEQ-style per-cluster quantizer updates, nested mini-batch updates, and CrackIVF-style adaptive mode are Tier 2 after the static speed/quality frontier is stable.
8. **Hardware dispatch must identify modern feature sets.** Record `avx512bw`, `avx512vbmi`, `avx512_vpopcntdq`, AVX-VNNI, NEON, SVE, and SVE2 in benchmark hardware profiles. Zen 5 should prefer AVX-512 kernels when the microbenchmarks agree.

## Implementation Sequence

1. Write this plan, add a Clostera-only benchmark script, and re-sync the remote repo cleanly because `/data/jack.dabrowski/clostera/repo/.git` is currently not a valid git repository.
2. Add profiling and metrics needed for diagnosis: per-stage Rust timing, exact dense inertia on sample/full data, compressed inertia, top-L candidate recall against exact dense nearest centroid, cluster-size stats, RSS, and CPU feature metadata.
3. Implement behavior-preserving speed work in current PQ paths: parallelize `fit_subspace_kmeans` assignment, replace empty-codeword full sort with heap/selection, parallelize `compute_codeword_distances`, add bucketed `PqKMeans` updates, and add conservative early stopping disabled by default.
4. Implement dense-centroid ADC clustering for codes-only use. This removes centroid quantization while still working when raw vectors are unavailable.
5. Implement hybrid exact-refine clustering for raw-vector workflows. Use top-L compressed candidate generation, exact raw-vector rescoring, streamed dense centroid updates, and encoded centroid refresh each iteration.
6. Add initialization and restart controls: deterministic k-means++, trimmed farthest-first, `nredo`, and exact-sample objective selection when raw vectors are available.
7. Add AVX-512 kernels and benchmark dispatch on `szymon3`; keep AVX2 as default if AVX-512 downclock or memory behavior loses.
8. Run Clostera-only variant sweeps, select defaults, then update README/notebook/benchmark artifacts only after the empirical winner is clear.
9. Add PDX raw-vector layout scaffolding and microbenchmarks against row-major assignment.
10. Add FlashAssign raw-vector assignment kernels for PQ training, dense Lloyd, and hybrid exact refinement.
11. Add weighted training support, then replace uniform/evenly-spaced training samples with lightweight coresets.
12. Add cosine-normalized API support first, then true spherical centroid updates and Tribase-style angle pruning.
13. Add Extended-RaBitQ and TurboQuant codec prototypes behind auto-mode experiments.
14. Add CoDEQ-style drift updates and nested mini-batch updates for streaming data.

## Benchmarkable Chunks Added After The 5-Dataset Sweep Launch

- **Dense exact lane:** default `Clusterer(k=..., quality_mode="auto")` now chooses Rust dense KMeans for in-memory raw arrays when `N`, `K`, and `D` imply a manageable exact Lloyd cost. This lane is intentionally disabled for path-like data, explicit compressed modes, `fastest=True`, and unknown `K` until dense auto-K selection is benchmarked.
- **FlashAssign exact lane:** `CLOSTERA_FLASH_EXACT=1` enables tiled fused L2 assignment for full exact hybrid refinement (`quality+hybrid-exact+flash`).
- **PDX pruning lane:** `CLOSTERA_PDX_EXACT=1` uses the 64-row vertical raw-vector layout; adding `CLOSTERA_PDX_PRUNE=1` enables exact early-abandon dimension pruning (`quality+hybrid-exact+pdx-prune`).
- **Lightweight coreset lane:** `training_sample="lightweight_coreset"` uses Bachem-style sensitivity sampling with Rust weighted PQ codebook updates (`quality+adc+coreset` in the benchmark harness for in-memory arrays).
- **PQ4 LUT calibration lane:** `CLOSTERA_PQ4_LUT_CALIBRATION=cluster` benchmarks per-centroid u8 LUT calibration for PQ4 FastScan shortlist/assignment variants.
- **Extended-RaBitQ lane:** a native multi-bit prototype codec scaffold is present for 1/4/7-bit estimator experiments. It is intentionally not part of auto-mode until estimator quality and speed are benchmarked.
- **Dense Hamerly lane:** `CLOSTERA_DENSE_HAMERLY=auto` or `1` enables exact Hamerly-style bound checks for dense L2. Local synthetic timing was mixed, so it remains opt-in until real datasets prove a stable win.
- **Dense previous-label bound lane:** `clostera-dense-exact-bound` / `CLOSTERA_DENSE_EARLY_ABANDON=auto` uses last iteration's labels as exact early-abandon bounds for row-major dense L2 assignment. This is exact but branchy, so it is benchmarked separately.
- **Allocator/cache-pressure lane:** dense and PQ training updates now choose Rayon chunk sizes from accumulator size, reducing excessive `K * D` / `Ks * Ds` thread-local allocations on large-K or high-D runs while preserving small-run parallelism.
- **PQ4 global-score fast path:** global-calibrated u8 PQ4 FastScan now compares accumulated `u16` scores directly and only computes exact `f32` lookup distance for the winning centroid, avoiding per-cluster/per-lane float reconstruction in the hot loop.
- **AVX-512 dense ILP lane:** explicit AVX-512 dense nearest-centroid assignment now evaluates eight centers per row tile, matching the Zen 5 / Sapphire Rapids need for higher independent accumulator count. `auto` still defaults to AVX2 until remote microbenchmarks prove AVX-512 wins.

## Production Training Sample Policy

The default PQ/OPQ training sample is now a deterministic uniform-random sample, not a percentage and not an evenly spaced prefix/proxy. The effective row count is:

```text
if N <= 4096: use all rows
target = codebook_size * points_per_codeword(codebook_size) * sqrt(M / 16).clamp(1, 2)
target *= 1.25 for OPQ
target *= 1.25 for D >= 1024
train_rows = round_up_to_1024(clamp(target, 4096, 65536))
if N <= 2 * train_rows: use all rows
```

`points_per_codeword` is intentionally higher for PQ4/small codebooks because each centroid gets fewer discrete values: 512 for `Ks <= 16`, 192 for `Ks <= 64`, and 64 for larger codebooks. Huge datasets hit the cap instead of scaling by percentage; tiny datasets use dense exact KMeans or full-data PQ training. `training_sample="even"` remains available for reproducible legacy comparisons, and `training_sample="lightweight_coreset"` is the experimental quality lane.

## Benchmark Plan

- Run only on `szymon3`, sequentially, pinned with `taskset -c 0-127`, with exactly `128` threads via `RAYON_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and `BLIS_NUM_THREADS`.
- Use paths exactly as requested: repo `/data/jack.dabrowski/clostera/repo`, datasets `/data/jack.dabrowski/clostera/datasets`, results `/data/jack.dabrowski/clostera/results`, logs `/data/jack.dabrowski/clostera/logs`, tmp `/data/jack.dabrowski/clostera/tmp`.
- First datasets: `fashion-mnist`, `20newsgroups`, `ag-news`, then `dbpedia-14`, then larger image/text embedding datasets already prescribed by hardening.
- Variants to run: current `clostera-fastest`, current `clostera-quality`, `fastest+speed-wins`, `quality+adc`, `quality+adc+nredo`, `quality+hybrid-L2`, `quality+hybrid-L4`, `quality+hybrid-L8`, `quality+hybrid-L16`, and AVX2/AVX512 dispatch variants where applicable.
- Metrics per row: dataset, variant, `K`, full pipeline time, PQ fit time, encode time, cluster/refine time, peak RSS, exact inertia, compressed inertia, reconstruction MSE, ARI, NMI, V-measure, homogeneity, completeness, purity, final cluster count, min/max cluster size, and top-L recall.
- Hardware profiles must include SIMD feature flags and runtime dispatch labels so AVX2, AVX-512, Zen 5, and NEON/SVE results are interpretable.
- Add benchmark-only competitor rows for PDXearch and fastkmeans after the Clostera-only default sweep is stable. Do not let those external runs slow the current Clostera-only iteration loop.
- Add a small-N, high-D acceptance point for LLM-prefill-style clustering: `N=64k`, `D=8192`, `K=512`.
- Pull result JSON/logs back to the local repo after each completed dataset/method so interrupted remote runs do not lose completed work.
- Use existing FAISS target JSON only for offline comparison tables after Clostera-only runs finish; do not execute FAISS/sklearn in this phase.

## Test Plan

- Rust correctness tests: scalar vs optimized ADC equality, hybrid `top_l=K` equals brute-force dense assignment for fixed centroids, hybrid `top_l=1` matches ADC top-1, dense centroid update matches scalar reference, and AVX2/AVX512/scalar kernels match within tolerance.
- Python tests: `Clusterer` default quality mode, `fastest=True` unchanged, new advanced knobs serialize/pickle correctly, memmap/parquet paths still work, auto-K still works with the selected clusterer.
- Regression tests: existing synthetic tests continue passing, current codes-only `PQKMeans` behavior remains available, deterministic seeds produce stable labels/objectives for the same thread budget.
- Performance gates: each stage must run local smoke tests, then a remote Clostera-only benchmark on the three completed hardening datasets before the next stage starts.

## Assumptions

- The goal is a speed-quality frontier, not one single configuration that dominates every metric on every dataset.
- Existing FAISS/sklearn hardening rows are frozen targets for this phase; no new external-library benchmark cycles will be spent.
- Hybrid refinement may become the default quality path only if it materially improves real-world quality without destroying full-pipeline time.
- PQ4/FastScan is no longer postponed: it is benchmarkable as a speed lane, while dense ADC and hybrid refinement remain the quality lanes that prevent optimizing only the old compressed objective.

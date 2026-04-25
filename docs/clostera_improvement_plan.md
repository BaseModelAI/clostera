# Clostera FAISS-Gap Improvement Plan

## Summary

Current Clostera clusters PQ codes with PQ-coded centroids, optimizing a compressed SDC-style objective. That explains why FAISS can be both faster and more accurate on real datasets. The first priority is therefore not more SIMD; it is replacing the quality path with dense-centroid ADC and hybrid exact top-L refinement while keeping the compressed dataset representation.

This phase benchmarks only Clostera variants on `szymon3`; FAISS and sklearn are not rerun. Existing hardening FAISS results remain fixed target rows for later comparison.

## Key Changes

- Add a Rust dense-centroid clustering path: dataset remains PQ encoded, centroids are kept as `f32`, assignment uses ADC lookup tables, and centroid updates use decoded or raw vector sums instead of PQ-code voting.
- Add a Rust hybrid refinement path for the high-level quality mode: compressed lookup produces top-L centroid candidates, exact dense distance rescoring chooses the winner, and dense centroids are updated from raw vectors.
- Keep `fastest=True` as the optimized compressed-only path; make the default quality path adaptive after benchmarks prove it: dense exact for small `K`, hybrid top-L for larger `K`.
- Add implementation knobs initially as advanced and experimental: `quality_mode`, `refine_exact_top_l`, `init`, `nredo`, `early_stopping`, and `metric`.
- Preserve the lower-level `PQEncoder` / `PQKMeans` codes-only workflow, while exposing `dense_centers_` and `encoded_centers_` for dense and hybrid modes.
- Add AVX-512 runtime dispatch on x86 for lookup scan, argmin, scaled add, and distance kernels behind `CLOSTERA_SIMD=auto|scalar|avx2|avx512`; default to `auto` only when microbenchmarks show a win.
- Add safe performance wins before risky FastScan work: parallel PQ subspace assignment, no full-sort empty reseeding, parallel symmetric codeword-distance build, bucketed/parallel center updates, conservative early stopping, and K-tiled lookup/top-L assignment.
- Defer PQ4/FastScan, AVQ, SOAR, residual/additive quantizers, and FHT-Kac default rotation until dense-centroid/hybrid quality closes the largest observed gap.

## Implementation Sequence

1. Write this plan, add a Clostera-only benchmark script, and re-sync the remote repo cleanly because `/data/jack.dabrowski/clostera/repo/.git` is currently not a valid git repository.
2. Add profiling and metrics needed for diagnosis: per-stage Rust timing, exact dense inertia on sample/full data, compressed inertia, top-L candidate recall against exact dense nearest centroid, cluster-size stats, RSS, and CPU feature metadata.
3. Implement behavior-preserving speed work in current PQ paths: parallelize `fit_subspace_kmeans` assignment, replace empty-codeword full sort with heap/selection, parallelize `compute_codeword_distances`, add bucketed `PqKMeans` updates, and add conservative early stopping disabled by default.
4. Implement dense-centroid ADC clustering for codes-only use. This removes centroid quantization while still working when raw vectors are unavailable.
5. Implement hybrid exact-refine clustering for raw-vector workflows. Use top-L compressed candidate generation, exact raw-vector rescoring, streamed dense centroid updates, and encoded centroid refresh each iteration.
6. Add initialization and restart controls: deterministic k-means++, trimmed farthest-first, `nredo`, and exact-sample objective selection when raw vectors are available.
7. Add AVX-512 kernels and benchmark dispatch on `szymon3`; keep AVX2 as default if AVX-512 downclock or memory behavior loses.
8. Run Clostera-only variant sweeps, select defaults, then update README/notebook/benchmark artifacts only after the empirical winner is clear.

## Benchmark Plan

- Run only on `szymon3`, sequentially, pinned with `taskset -c 0-127`, with exactly `128` threads via `RAYON_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and `BLIS_NUM_THREADS`.
- Use paths exactly as requested: repo `/data/jack.dabrowski/clostera/repo`, datasets `/data/jack.dabrowski/clostera/datasets`, results `/data/jack.dabrowski/clostera/results`, logs `/data/jack.dabrowski/clostera/logs`, tmp `/data/jack.dabrowski/clostera/tmp`.
- First datasets: `fashion-mnist`, `20newsgroups`, `ag-news`, then `dbpedia-14`, then larger image/text embedding datasets already prescribed by hardening.
- Variants to run: current `clostera-fastest`, current `clostera-quality`, `fastest+speed-wins`, `quality+adc`, `quality+adc+nredo`, `quality+hybrid-L2`, `quality+hybrid-L4`, `quality+hybrid-L8`, `quality+hybrid-L16`, and AVX2/AVX512 dispatch variants where applicable.
- Metrics per row: dataset, variant, `K`, full pipeline time, PQ fit time, encode time, cluster/refine time, peak RSS, exact inertia, compressed inertia, reconstruction MSE, ARI, NMI, V-measure, homogeneity, completeness, purity, final cluster count, min/max cluster size, and top-L recall.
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
- PQ4/FastScan is intentionally postponed until the objective mismatch is fixed, because faster SDC would still optimize the wrong objective.


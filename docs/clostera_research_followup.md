# Clostera Research Follow-Up

Date: 2026-04-25

This note records the second-pass review of `IMPROVEMENTS_*.md` and the web research checked before the follow-up implementation.

## Sources Checked

- Faiss clustering parameters: <https://faiss.ai/cpp_api/struct/structfaiss_1_1ClusteringParameters.html>
- Faiss library paper: <https://arxiv.org/abs/2401.08281>
- Faiss FastScan wiki: <https://github.com/facebookresearch/faiss/wiki/Fast-accumulation-of-PQ-and-AQ-codes-%28FastScan%29>
- ScaNN anisotropic vector quantization: <https://arxiv.org/abs/1908.10396>
- SOAR: <https://arxiv.org/abs/2404.00774>
- RaBitQ: <https://arxiv.org/abs/2405.12497>
- Practical/asymptotically optimal RaBitQ extension: <https://arxiv.org/abs/2409.09913>
- TurboQuant: <https://arxiv.org/abs/2504.19874>

## What Was Missed In The First Pass

- `init`, `nredo`, and `early_stopping` were exposed in Python but did not affect the Rust fit loop.
- The `"pq-kmeans++"` default name was inaccurate: the Rust default was deterministic farthest-first.
- The Clostera-only benchmark had a `quality+adc+nredo` variant name, but it did not actually set multiple restarts.
- `lookup_table_bytes` still defaulted to a 1 GiB table budget, despite the improvement notes calling out a smaller safer default.
- PQ codebook training still assigned rows serially inside each subspace.
- Empty-codeword reseeding in PQ training still sorted every row to replace only a few empty codewords.
- Auto-K candidate fits were evaluated sequentially.
- `PqKMeans` center updates were still built around a single sequential dense count pass.

## Implemented Now

- Added Rust initialization modes: `farthest_first`, `kmeans++`, and `random`.
- Preserved existing behavior by making `farthest_first` the default; the old `"pq-kmeans++"` spelling remains accepted and now maps to real k-means++.
- Added conservative Rust early stopping, disabled by default.
- Added Python-level `nredo` restart selection using the final objective from each deterministic redo.
- Made the Clostera variant benchmark run `quality+adc+nredo` with four redos.
- Lowered the Python default lookup-table budget to `64 << 20`.
- Parallelized PQ subspace assignment.
- Replaced full-sort empty-codeword reseeding with bounded top-row selection.
- Parallelized Auto-K candidate fits.
- Reworked compressed `PqKMeans` center voting around per-cluster buckets, allowing parallel updates without a huge per-thread `K * M * Ks` count tensor.
- Added a Rust PQ4 packed-code layout for `Ks=16`, using 32-row blocks and two 4-bit subquantizer codes per byte.
- Routed compressed and ADC lookup assignment through the packed PQ4 layout when available.
- Routed hybrid exact-refine top-`L` shortlist generation through the same packed PQ4 layout when available.
- Added an experimental `CLOSTERA_PQ4_FASTSCAN=1` lane with globally quantized `u8` PQ4 lookup tables and shuffle-based AVX2, AVX-512BW, and NEON scan kernels; the selected cluster still reports exact `f32` lookup distance for metrics.
- Added Clostera-only benchmark variants for `fastest+pq4`, `quality+adc+pq4`, and `quality+hybrid-L4+pq4`, including actual `M`, `Ks`, bit width, and packed-assignment metadata in each result row.
- Reworked dense centroid updates to bucket rows by cluster and compute cluster-local accumulators, avoiding repeated per-task `K * D` accumulator allocation/reduction and reducing cache-line churn in ADC/hybrid M-steps.
- Reused hybrid top-`L` candidate buffers per Rayon worker/block instead of allocating a fresh vector for every row.

## Frontier Lanes

- PQ4/FastScan, 4-bit packed SoA layouts, and AVX-512 kernels are not rejected. The packed layout and first quantized register-LUT kernels are now benchmarkable; remaining work is per-tile/per-subspace quantization calibration and auto-mode selection.
- AVQ/cosine/spherical clustering is the metric-objective lane. ScaNN AVQ is directly relevant, and the gate is quality on cosine-heavy embedding datasets without making users tune low-level knobs.
- SOAR is the redundant-shortlist lane. It should be adapted as candidate generation for hybrid exact refinement rather than copied as an ANN index.
- RaBitQ and TurboQuant are new encoder-family lanes. They should be evaluated as Rust quantizer backends behind auto-mode once their distance estimators pass correctness and speed tests.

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

## Still Deferred

- PQ4/FastScan, 4-bit packed SoA layouts, and AVX-512 kernels need a dedicated design and benchmark pass. Faiss FastScan is built around packed batches and quantized LUTs, not a small drop-in kernel.
- AVQ/cosine/spherical clustering remains a separate metric/objective change. ScaNN AVQ is directly relevant, but it needs objective tests on cosine-heavy datasets before becoming a default.
- SOAR is an ANN indexing/rescoring strategy, not a direct k-means update rule. It may be useful later for redundant candidate generation, but not as a quick clustering patch.
- RaBitQ and TurboQuant are promising newer quantization families. They target vector search compression and online/data-oblivious quantization rather than the current PQ-k-means objective, so they should be evaluated as separate encoders or refinement backends.

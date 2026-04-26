# Clostera Improvement & Experimentation Roadmap

> **Audience.** A senior coding agent or engineer with strong Rust, SIMD, and
> clustering/quantization background. This document is written to be executed,
> not just read. Every item is meant to be turned into a concrete branch,
> benchmark, and PR.
>
> **Source repo.** `https://github.com/BaseModelAI/clostera`
> **Reference repo.** `https://github.com/DwangoMediaVillage/pqkmeans` (original)
> **Authoritative comparators.** FAISS (Meta, `facebookresearch/faiss`), ScaNN
> (Google, `google-research/scann`), RaBitQ-Library (NTU, `VectorDB-NTU/RaBitQ-Library`).
>
> **Why this roadmap exists.** Clostera is already a strong rewrite of
> `pqkmeans`: 25–30× faster encoding than the original, deterministic,
> single-machine, no GPU. But on real-world workloads the project has reported
> *equal or sub-par clustering quality vs FAISS*, and `clostera-quality` pays an
> 18× encoding cost over `clostera-fastest` (131 s vs 7 s on the 10M × 2048
> checkpoint) for a 2.25× MSE reduction. The state of the art around it has
> moved substantially: FAISS now has PQ4 FastScan, AVX-512 fused L2+argmin
> kernels, additive quantizers, and IndexIVFRaBitQ; ScaNN has anisotropic
> vector quantization and SOAR. None of these are reflected in clostera yet.
> This roadmap closes that gap.

---

## 0. Reading list before starting

The agent **must** internalize these before touching code:

1. Jégou, Douze, Schmid, *Product Quantization for Nearest Neighbor Search*, IEEE TPAMI 2011.
2. Ge, He, Ke, Sun, *Optimized Product Quantization*, IEEE TPAMI 2014. (OPQ)
3. André, Kégl, Szegedy, *Cache Locality is not Enough: High-performance Nearest Neighbor Search with Product Quantization Fast Scan*, VLDB 2015.
4. André et al., *Quicker ADC: Unlocking the Hidden Potential of Product Quantization with SIMD*, IEEE TPAMI 2020.
5. Guo, Sun, Lindgren, et al., *Accelerating Large-Scale Inference with Anisotropic Vector Quantization* (ScaNN/AVQ), ICML 2020.
6. Sun, Simcha, Dopson, Guo, Kumar, *SOAR: Improved Indexing for Approximate Nearest Neighbor Search*, NeurIPS 2023.
7. Gao, Long, *RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search*, SIGMOD 2024.
8. Bahmani et al., *Scalable K-Means++* (k-means||), VLDB 2012.
9. Elkan, *Using the Triangle Inequality to Accelerate k-Means*, ICML 2003.
10. Hamerly, *Making k-means even faster*, SDM 2010.
11. Ding, Zhao, Shen, Musuvathi, Mytkowicz, *Yinyang K-means*, ICML 2015.
12. Douze et al., *The Faiss library*, arXiv 2401.08281, 2024 (the FAISS paper of record).
13. Matsui, Yamasaki, Aizawa, *PQk-means: Billion-scale Clustering for Product-quantized Codes* (the algorithm clostera rebuilds).
14. FAISS `CHANGELOG.md` and the wiki pages "How to make Faiss run faster",
    "Fast accumulation of PQ and AQ codes", "Implementation notes",
    "Additive quantizers", "Binary indexes" (RaBitQ section).
15. Source-read: `faiss/impl/pq4_fast_scan*.cpp`,
    `faiss/utils/distances_fused/avx512.h`,
    ScaNN `scann/scann_ops/cc/scann/*` (avq, soar).

A two-page internal memo summarizing items 1–7 in clostera's notation is a
prerequisite for the rest of the roadmap. Do not skip this step.

---

## 1. Critical analysis of the current clostera design

The README and `Cargo.toml` (v1.0.4, edition 2024, deps: `ndarray 0.17 + rayon
+ blas`, `ndarray-linalg 0.18`, `rand_chacha 0.9`, `rayon 1.11`) tell us most
of what we need. The architecture choices, judged against modern PQ practice:

### 1.1 What is good and should not regress

- Rust core, deterministic seeds, `rand_chacha` for reproducibility.
- Rayon-parallel hot paths, BLAS/LAPACK for dense math.
- NEON kernels for sub-vector sizes 4, 8, 16, 32, 64 — covers Apple Silicon
  realistically.
- Default OPQ-on quality path (most users do not know to set it).
- Auto-K with `centroid_silhouette` working at 20/20 on the synthetic suite.
- Out-of-core parquet streaming + memmap spill for codes.
- Manylinux + macOS x86_64/arm64 wheels, statically linked OpenBLAS.

These constraints are non-negotiable. **Every change below must preserve
deterministic output given a seed, must not require a GPU, and must keep
single-machine wheels under the current size budget.**

### 1.2 What is materially wrong or outdated

The following are the design decisions to revisit, in order of likely impact
on the "sub-par results compared to FAISS" complaint:

**A. The cluster assignment kernel is 8-bit PQ with 256 codewords per
subspace.** This is the classic Jégou/Matsui setup. It is *not* what FAISS or
ScaNN use for hot-path scoring anymore. PQ4 FastScan (4-bit codes, 16
codewords per subspace, codes laid out in blocks of 32 vectors with a
SIMD-shuffle lookup-add loop) is roughly *one order of magnitude* faster than
8-bit PQ at the same memory budget, because the lookup table fits in SIMD
registers and the shuffle replaces a gather. Clostera's "lookup-accumulate-
and-select kernel" is the right *idea* but is implemented over 256-entry LUTs
in RAM, which on AVX2/NEON is exactly the slow path FastScan was designed to
replace. This single change is the biggest cluster-time speedup on the table.

**B. OPQ rotation is a learned dense `D × D` orthogonal matrix.** Training it
takes a sequence of `(rotated training matrix) → per-subspace k-means → SVD →
new rotation` rounds, each pass dominated by an `N_train × D × D` GEMM. This
is the 131 s in `clostera-quality`. Recent work (RaBitQ; SpinQuant;
ButterflyQuant; Fast Hadamard rotation in `rabitq-rs`) has shown that
**structured pseudo-orthogonal rotations**, especially Walsh–Hadamard and
Kac–style "FHT-Kac" rotators, give 95–99 % of the OPQ quality at *O(D log D)*
per vector instead of *O(D²)* — and can be applied in fixed time independent
of training set size. The rabitq-rs `FhtKacRotator` reports 100–500× faster
index building for `>100k` vectors with `<1 %` accuracy loss vs full learned
rotation. Clostera should expose this as the default OPQ-quality rotation.

**C. The rotation is trained over the entire training set (or `train_rows`
sampled vectors).** OPQ's rotation does not need millions of vectors. FAISS's
own k-means defaults to `max_points_per_centroid = 256`, so a 65k codebook is
trained on ~16M vectors *at most* and usually much less. Clostera's defaults
allow the OPQ pass to look at 32k–full-set training rows; the marginal
information past ~64k–256k for a 256-codeword codebook is negligible.

**D. PQ k-means in code space uses Lloyd iterations only.** No
triangle-inequality bounds (Elkan/Hamerly/Yinyang), no caching of inter-center
distances, no partial-sum reuse across iterations. For `K ≥ 64` and modest M,
this leaves a 2–10× speedup on the table. The K-sweep table in clostera's own
README shows clustering time growing 7× from `K=16` to `K=256`; with Hamerly
bounds the slope flattens dramatically.

**E. Cluster init is "deterministic farthest-first in PQ code space".** This
is fine but not optimal. k-means|| (Bahmani et al., scalable k-means++) gives
the same `O(log k)` competitive guarantee as k-means++, parallelizes
naturally, and consistently beats farthest-first on cost-after-Lloyd in
published comparisons. It is also the seeding FAISS uses through its
`Clustering` object.

**F. There is no anisotropic / score-aware loss.** ScaNN's central insight
since 2020 is that for downstream MIPS or top-K retrieval, the "right"
quantization loss penalizes error *parallel to the data vector* (or to the
expected query direction) more than orthogonal error. Clostera optimizes pure
reconstruction MSE. This is exactly the "sub-par vs FAISS clustering" you see
when downstream consumers measure recall, not MSE — FAISS's IVFPQ pipeline
*plus* its built-in OPQ rotation already partially closes this gap because the
rotation makes per-subspace variance more uniform, but anisotropic loss is
strictly stronger.

**G. There is no spilling / multi-assignment.** ScaNN's SOAR (NeurIPS 2023)
shows that giving each vector a primary *and* secondary cluster assignment —
where the secondary residual is encouraged to be perpendicular to the primary
residual — improves recall at fixed search cost. Clostera assigns each vector
to exactly one centroid. For consumers who use clostera labels to build an
ANN/MIPS index downstream (the project's stated audience: "embeddings,
recommendations, retrieval"), this is the largest *quality* win on the
roadmap.

**H. No polysemous prefilter.** Polysemous codes (Douze et al., ECCV 2016)
let you replace expensive PQ ADC distance with a cheap Hamming popcount
prefilter for vectors that are clearly far. For PQ k-means assignment, this
turns into a quick pruning of "definitely wrong" centroids before the LUT-add
loop. Free quality-neutral speedup.

**I. Default `M ≈ sqrt(D)`.** For `D = 2048`, this is `M = 45` (rounded to
divisor) or so. FAISS practice for similar workloads is `M = D / 2` (with
4-bit) or `M = D / 4` (with 8-bit), giving denser codes that produce
substantially lower MSE at the same byte count. Clostera trades fewer bytes
for fewer subspaces; that is the wrong trade for "quality" mode.

**J. Auto-K BIC scoring is essentially broken.** 3/20 exact matches with
50.40 mean absolute error (per clostera's own benchmark) means the
formulation is inappropriate for PQ-code-space data. Either fix the
likelihood model (BIC over a per-subspace categorical mixture, not a Gaussian
in code space) or remove it from the documented options. Quietly shipping a
selector that fails 85 % of the time damages trust.

**K. `lookup_table_bytes = 1 << 30` (1 GiB) default.** This is enormous and
on small machines or shared environments will trigger swap. The actual LUT
for one query against `K` centers is `K × M × 4 bytes` (float32) — at `K =
256`, `M = 64` that is 64 KiB. Even with batched queries and per-thread
buffers, a 1 GiB cap is two orders of magnitude too generous as a default.
Lower it to `64 << 20` (64 MiB) and document that bumping it helps only for
very large `K × nq` batches.

**L. No cross-iteration reuse.** Each Lloyd iteration recomputes inter-center
distances from scratch and rebuilds LUTs. FAISS's k-means caches the
`||c||²` term and the `c_i · c_j` Gram matrix for the bound checks; clostera
does not.

**M. The Apple Silicon path stops at NEON.** It does not exploit Apple's AMX
matrix accelerator (reachable via the Accelerate framework's `cblas_sgemm` or
via `BNNS`). The OPQ rotation GEMM and the centroid `D × K` matmul are the
two operations where AMX gives 4–8× over hand-rolled NEON.

**N. No real-world recall benchmark.** All the published quality numbers are
on deterministic synthetic Gaussian / block-mixed datasets where purity and
ARI are easy to saturate. There is no SIFT1M / Deep1M / GIST1M / OpenAI /
Glove benchmark in the repository. *This is the single biggest reason the
"sub-par vs FAISS" claim is hard to debug from outside.* Fix the benchmark
suite first; then everything else can be evaluated against ground truth.

### 1.3 What is *correct* and may be tempting to change but should not

- Default `Ks = 256` (8-bit codes) for the storage path. PQ8 reconstructs
  noticeably better than PQ4 at the same M. The trick (Tier 1 below) is to
  use **PQ8 for storage and PQ4 FastScan for assignment LUTs only**, the way
  IndexIVFPQFastScan does.
- Deterministic seeds. Do not regress.
- The `Clusterer` / `PQEncoder` / `PQKMeans` split. Keep the high-level façade.
- BLAS/LAPACK as a hard dependency. Anything that purports to remove it is a
  net loss for the quality path.

---

## 2. Phase 0 — Diagnostics first (Week 0–1, blocking)

Do not write any algorithm changes before this is done. The "sub-par vs
FAISS" claim is currently un-falsifiable because the benchmark suite measures
the wrong things.

### 2.1 Add real-world recall benchmarks

Add the following to `benches/` and to a new `scripts/benchmark_real.py`:

| Dataset      | N        | D    | Purpose                      |
|--------------|----------|------|------------------------------|
| SIFT1M       | 1 M      | 128  | Canonical PQ benchmark       |
| Deep1M       | 1 M      | 96   | Modern CNN features          |
| GIST1M       | 1 M      | 960  | High-D, slowly-varying       |
| Glove-100    | 1.18 M   | 100  | Cosine / inner-product       |
| MS MARCO-1M  | 1 M      | 768  | Dense retrieval embeddings   |
| OpenAI-5M    | 5 M      | 1536 | Large modern embeddings      |
| BIGANN-10M   | 10 M     | 128  | Scale stress (subset of 1B)  |

For each, report the following metrics, measured against ground-truth nearest
neighbors computed once with brute-force float32:

- **Recall@1, Recall@10, Recall@100** of "labels match the cluster of the
  ground-truth nearest neighbor" (this is the meaningful "clustering
  quality" metric for downstream retrieval, not purity).
- **Reconstruction MSE** (already tracked).
- **Quantization MIPS error**: `|<q, x> − <q, x̂>|` averaged over query/db
  pairs; this is the metric ScaNN's AVQ targets.
- **Inter-cluster boundary stability** under seed perturbation: ARI between
  two runs with consecutive seeds.

Run all of FAISS `Kmeans`, FAISS `IndexIVFPQ` (treating IVF list as the
cluster), FAISS `IndexIVFPQFastScan`, FAISS `IndexIVFRaBitQ` (since v1.10),
`clostera-fastest`, and `clostera-quality` on each. Commit the resulting JSON
under `benchmarks/results/realworld-*.json` and render plots into
`docs/assets/`.

### 2.2 Add per-stage profiling

Wire `pprof-rs` (or `tracy_client`) behind a `--features profiling` flag.
Emit a flamegraph for:

- One full `Clusterer.fit_transform` on Deep1M.
- One OPQ rotation iteration in isolation.
- One PQ k-means Lloyd iteration in isolation.

Commit baseline flamegraphs as `docs/assets/profile_*.svg`. Every Tier 1
PR must link to a before/after pair.

### 2.3 Add stability harness

A new `tests/quality_stability.rs` that runs Deep1M with seeds 0..9 and asserts
ARI ≥ 0.95 between consecutive seeds. This catches regressions where a kernel
"looks faster" but is actually flapping.

**Exit criterion for Phase 0.** A maintainer can answer the question
"On what real dataset is clostera worse than FAISS, and by how much, on what
metric?" with a number and a flamegraph. Until that is true, every other item
on this roadmap is speculative.

---

## 3. Tier 0 — Quick wins (Weeks 1–3, low risk, large ratio)

Each of these is bounded in scope. Each should ship as its own PR with its
own benchmark. None require changing the public API.

### 3.1 FHT-based rotation as the default OPQ rotator

**Motivation.** OPQ's dense `D × D` learned rotation is the dominant cost in
`clostera-quality`. Replacing it with a **randomized Walsh–Hadamard rotation
plus learned diagonal sign and permutation** (the construction used by RaBitQ
and by SpinQuant) preserves orthogonality, gives 95–99 % of the OPQ quality
on standard benchmarks, and runs in `O(D log D)` per vector with no learned
matrix at all in the simplest variant.

**Algorithm (FHT-Kac rotator, deterministic given seed).**

1. Pad `D` to the next power of two `D_pad`. Store the pad amount.
2. Sample three independent diagonal sign vectors `s1, s2, s3 ∈ {−1, +1}^D_pad`
   from `ChaCha20Rng(seed)`.
3. The rotation `R(x)` is
   `H ∘ Diag(s3) ∘ H ∘ Diag(s2) ∘ H ∘ Diag(s1)` where `H` is the unnormalized
   Walsh–Hadamard transform (in-place butterfly, `O(D log D)`).
4. Inverse is the same with `s1, s2, s3` reversed and `H` self-inverse up to
   the `1/D_pad` scale.

**Implementation.**

- New module `src/rotation/fht.rs` exposing
  `FhtRotator { d_pad: usize, signs: [Vec<i8>; 3] }` with `apply(&mut [f32])`
  and `apply_inverse(&mut [f32])`.
- Use `wide` or hand-rolled NEON/AVX2 intrinsics for the butterfly. There is
  a reference implementation in
  `RaBitQ-Library/include/rabitqlib/quantization/rotator.h` to crib from.
- A trait `Rotator { fn apply_inplace(&self, x: &mut [f32]); fn ... }` with
  three impls: `IdentityRotator`, `LearnedDenseRotator` (the existing OPQ
  rotation, kept for the strict-quality path), and `FhtRotator`.
- New `Clusterer` knob `rotation: RotationKind` with values
  `Off | FhtKac | LearnedDense`. Default to `FhtKac` for `Clusterer(...,
  fastest=False)`. `LearnedDense` remains available for users who care about
  the last 1–2 % of MSE.

**Validation.**

- On Deep1M with `M=16, Ks=256`, FHT-Kac rotation must reach within
  `≤ 1.05 ×` of the LearnedDense MSE.
- Encoding time on the 10M × 2048 checkpoint must drop from `131 s` to
  `≤ 25 s`.
- Determinism harness must pass.

**Pitfalls.**

- Hadamard requires `D_pad = 2^k`. Embeddings with `D = 768, 960, 1536` are
  not powers of two; you *must* pad with zeros and unpad on inverse.
- NEON has no native Hadamard butterfly; write the inner loop with `vfmaq`
  pairs.
- Beware `f32` accumulation drift across many butterflies in `D = 4096+`;
  use `f32` but verify with a debug `f64` reference.

### 3.2 Subsample OPQ training to a bounded sample

**Motivation.** A 256-codeword codebook trained on more than ~256k vectors
hits diminishing returns. Even FAISS's classical k-means defaults to
`max_points_per_centroid = 256`.

**Implementation.**

- In `src/encoder/opq.rs` (or wherever the OPQ rotation training loop lives),
  cap the training matrix used for the rotation update at
  `min(N, max(64_000, 256 * Ks * M_factor))` rows, deterministically sampled
  via `ChaCha20Rng(seed).choose_multiple(...)`.
- Expose `opq_train_rows: Option<usize>` on `PQEncoder` / `OPQEncoder`. None
  means "use the bounded default".
- Document that this is *only* for the rotation; the per-subspace k-means
  training that follows can still see more vectors.

**Validation.** MSE on Deep1M / SIFT1M with the bound must be within 0.5 %
of the unbounded version. Encoding time at 10M × 2048 must drop further to
`≤ 10 s` even with `LearnedDense` rotation, because the rotation update GEMM
no longer scales with N.

### 3.3 Squared-norm + GEMM trick in sub-codebook k-means training

**Motivation.** Per-subspace k-means in OPQ training currently computes
distances in the obvious `(x − c)²` form. The standard FAISS trick is

```
||x − c||² = ||x||² − 2 ⟨x, c⟩ + ||c||²
```

Then `⟨x, C⟩` is one big `N × K` GEMM (route through OpenBLAS), and the two
norm terms are precomputed once per iteration. For high `D_sub` and high `K`,
this is 3–10× faster than naïve distance loops *and* numerically more stable.

**Implementation.**

- In each iteration of the per-subspace k-means inside `src/encoder/pq.rs`:
  1. Compute `xnorm = sum_axis(x*x, axis=1)` once per Lloyd round.
  2. Compute `cnorm = sum_axis(c*c, axis=1)` after the centroid update.
  3. `D_partial = -2 * x.dot(c.T)` via `sgemm`.
  4. Add `xnorm[:, None] + cnorm[None, :]` (or skip `xnorm` entirely since
     it does not affect argmin).
  5. Argmin row-wise.
- Keep the path generic over `K` so it falls back to the current loop for
  `K < 8` (the GEMM overhead does not pay off).

**Validation.** Per-subspace k-means iteration time on `D_sub = 32, K = 256,
N = 1M` must drop ≥ 3×. Reconstruction MSE must be bit-identical to the old
implementation on a fixed seed (this is a numerically equivalent rewrite, not
an algorithmic change).

### 3.4 Right-size `lookup_table_bytes`

**Motivation.** 1 GiB is excessive for the actual LUT footprint; it just
encourages the runtime to over-allocate per-thread buffers.

**Implementation.**

- Lower default to `64 << 20`.
- Add a `verbose=True` log line at fit time: `"LUT budget: {} MiB, actual peak
  used: {} MiB"`.
- Add a debug assertion that peak LUT usage never exceeds the budget.

### 3.5 Tighten default `num_subquantizers`

**Motivation.** `M ≈ sqrt(D)` is too coarse for the quality path. FAISS
practice for `D = 768–2048` is `M = D / 4` with 8-bit (PQ8) or `M = D / 2`
with 4-bit (PQ4-FastScan).

**Implementation.**

- In the `infer_num_subquantizers(d)` helper, change the heuristic to:
  - `fastest = True` (PQ8 only): `M = max(8, d / 8)`.
  - Default (quality, will eventually use PQ4-FastScan from 3.1+Tier 1):
    `M = max(8, d / 4)`.
- Round to the nearest divisor of `D_padded` (FHT path) or `D` (no-pad path).
- Document the change in CHANGELOG and add a deprecation note pointing at
  explicit `num_subquantizers=` for users who want the old behaviour.

### 3.6 Fix or retire BIC for auto-K

**Motivation.** A method documented as supported but failing 85 % of the time
is a footgun.

**Implementation.**

- Replace the current Gaussian-likelihood BIC, which is misspecified for
  PQ-code-space data, with one of:
  1. A categorical-mixture BIC where each subspace contributes
     `−2 * sum_i log P(code_i | cluster) + p * log(N)` with
     `P(code | cluster) = histogram(code, bin=cluster) / count(cluster)`. This
     is the correct generative model for PQ codes.
  2. Or remove `bic` from the documented set and gate it behind
     `auto_k_method = "experimental_bic"`.
- Add a regression test: BIC must hit ≥ 15/20 on the existing synthetic
  sweep before being re-enabled as a documented option.

### 3.7 LUT precomputation reuse across Lloyd iterations

**Motivation.** Each Lloyd iteration currently rebuilds `LUT[m][k]` for every
sub-quantizer × cluster-center pair, including pairs whose center did not move
(or barely moved) since the last iteration.

**Implementation.**

- After the centroid update, compute `move[k] = ||c_k_new − c_k_old||²`
  and a global movement statistic `δ_max = max_k move[k]`.
- Maintain a per-cluster generation counter; rebuild `LUT[*][k]` only when
  `move[k] > 0`. Skip the rebuild entirely on iterations where `δ_max < ε`.
- This is the same idea as Yinyang but at the LUT-rebuild granularity, much
  cheaper to implement, and gives 1.3–2× on the last few Lloyd iterations.

---

## 4. Tier 1 — Core algorithmic upgrades (Weeks 3–10)

These are the changes that should close the FAISS quality gap and unlock the
next order of magnitude in cluster-time speed.

### 4.1 PQ4-FastScan kernel for cluster assignment **(highest impact)**

**Motivation.** This is the single largest performance lever in the whole
roadmap. Clostera's current assignment-time complexity is dominated by 256-
entry LUT lookups in RAM. PQ4-FastScan replaces them with 16-entry LUTs that
fit in a SIMD register and are accessed via shuffle (`pshufb` on x86,
`vqtbl1q_u8` on NEON), processing 32 vectors per inner iteration. André et
al.'s benchmarks show ~10× speedup at equivalent or better quality when
combined with the right `M`.

**Important architectural choice.**

Clostera currently uses 8-bit PQ codes for *both* storage and assignment. The
right design is the FAISS one:

- **Storage codes**: PQ8 with `Ks = 256`. Decoding fidelity is needed for
  `inverse_transform` and for the OPQ rotation update. Keep these.
- **Assignment LUTs**: PQ4 with `Ks_assign = 16`, derived from the PQ8
  codebook by collapsing each PQ8 sub-codebook into 16 super-codewords via a
  one-time mini k-means, with the assignment code computed as
  `code_assign = lookup_pq4[code_pq8]`.

This dual-code design lets the cluster-assignment hot loop use the full
FastScan SIMD path while keeping reconstruction quality unchanged.

**Implementation steps.**

1. New module `src/fastscan/` with submodules `fastscan/x86_avx2.rs`,
   `fastscan/aarch64_neon.rs`, `fastscan/scalar.rs`, gated by `cfg(target_*)`.
2. Memory layout: codes for 32 vectors × 2 sub-quantizers packed into a 32-byte
   block, low nibble = sub-quantizer `m`, high nibble = sub-quantizer `m+1`.
   This is exactly the FAISS bbs=32 layout in `faiss/impl/pq4_fast_scan.h` —
   crib the diagram and packing macros directly (FAISS is MIT-licensed,
   compatible with clostera's MIT licence; cite in the file header).
3. The inner kernel for one `(query, block_of_32_vectors, m, m+1)`:
   - Load 16-byte LUT for sub-quantizer `m` and `m+1` into a SIMD register.
   - Load the 32-byte code block.
   - Mask low nibble, shuffle to get 32 LUT values for `m`.
   - Right-shift, mask, shuffle for `m+1`.
   - Saturating add to a 16-bit accumulator (two halves, even / odd
     sub-quantizers, to avoid cross-lane ops on AVX2).
4. After all `M` sub-quantizers, run argmin within the 32-vector block.
5. Reduce across blocks with the existing SIMD argmin you already have for
   the NEON kernel.
6. Quantize the float LUT to 8-bit unsigned with `(d − A) * B` where `A` and
   `B` are chosen per query so the LUT range fits in `[0, 255]` without
   saturating any of the small-distance entries. Compute `A, B` once per
   query as in `faiss/impl/pq4_fast_scan_search_qbs.cpp`. Track the max
   distance error and assert it is below a threshold.

**Defaults after this lands.**

- `clostera-fastest`: `Ks = 16` everywhere, FastScan kernel only. Smaller
  storage, much faster.
- `clostera-quality`: PQ8 storage codes + PQ4 assignment LUTs as above.
- A new `clostera-extreme-fast`: `M = D/2`, FastScan, no rotation.

**Validation.**

- Cluster-time speedup ≥ 6× on the 10M × 2048 checkpoint at `K = 64`.
- Recall@1 on Deep1M and SIFT1M within 1 % of the PQ8 path (worst case; in
  many configurations FastScan with re-ranking *beats* PQ8).
- Determinism preserved.

**Pitfalls.**

- The 8-bit LUT quantization can saturate on heavy-tailed datasets. Build a
  fallback that detects saturation (any LUT entry == 255 *and* min distance
  is achieved at it) and falls back to int16 LUTs (the FAISS `implem=10/12`
  path).
- AVX-512 downclocking still hurts on older Intel; provide an AVX2-only fast
  path and a `FAISS_OPT_LEVEL`-equivalent env var
  (`CLOSTERA_OPT_LEVEL = avx2 | avx512 | avx512_spr`) to force a level.
- Apple M-series has no `pshufb` but has `tbl/tbx`; the NEON path is in fact
  *cleaner* than the AVX2 path here. Test on M1 and M3.

### 4.2 Hamerly bounds in PQ-code-space k-means

**Motivation.** The K-sweep in clostera's README shows clustering time
growing roughly linearly in `K`. Hamerly's algorithm with one upper bound +
one lower bound per point + cluster-pair distances reduces the assignment
work by 80 %+ once the clustering stabilizes, with zero quality change vs
Lloyd. It is exactly the same answer as Lloyd, just faster.

**Implementation.**

- In `src/clusterer/pqkmeans.rs` (or equivalent), maintain:
  - `ub[i]`: upper bound on `d(x_i, c_{a_i})`.
  - `lb[i]`: lower bound on `d(x_i, c_j)` for the second-closest center.
  - `s[k]`: half the distance from `c_k` to its nearest other center.
  - `δ[k]`: how far `c_k` moved in the last update.
- Skip the inner loop over centers entirely when `ub[i] ≤ s[a_i]` and
  `ub[i] ≤ lb[i]`.
- Update `ub` and `lb` after the centroid update using the triangle
  inequality.
- Distances are PQ-domain LUT-add distances; the bounds themselves are
  scalar f32 — same arithmetic as FAISS Hamerly k-means.

**Yinyang option.** Once Hamerly works, add a Yinyang variant gated behind a
feature flag. Yinyang groups centers and keeps a lower bound per group; for
`K ≥ 256` it dominates Hamerly. For `K ≤ 128` Hamerly is simpler and
competitive — keep both, dispatch by `K`.

**Validation.**

- Output labels bit-identical to the current Lloyd implementation under the
  same seed.
- `K = 256` cluster time on `200k × 2048` drops from `0.315 s` to `≤ 0.10 s`
  (target).

### 4.3 Anisotropic / score-aware k-means loss

**Motivation.** ScaNN's central engineering result. For consumers whose
downstream task is MIPS or top-K retrieval (clostera's stated audience),
optimizing reconstruction MSE is the wrong objective. The score-aware loss
weights the squared error of the residual *parallel to the data vector*
(`r∥`) by a factor `η > 1` relative to the orthogonal residual (`r⊥`):

```
L(x, x̂) = η · ||r∥||² + ||r⊥||²    where r = x − x̂
```

For Gaussian-like data, ScaNN's paper derives `η = 4–5` for top-1 retrieval.

**Implementation.**

- New `src/loss.rs` with `enum QuantizationLoss { Mse, Anisotropic { eta: f32 } }`.
- Wire it through:
  - Sub-codebook k-means: change the centroid update step from a simple mean
    to the closed-form "weighted parallel/orthogonal mean" derived in the
    ScaNN paper (Sec. 3, eqn. 7). The update is still one matrix solve per
    cluster, just with a non-identity weight matrix.
  - Cluster-assignment step: distance-to-centroid becomes
    `η ||r∥||² + ||r⊥||²` instead of `||r||²`. This costs one extra dot
    product per (point, candidate-centroid) pair; quantize as part of the
    LUT generation.
- Expose `Clusterer(loss="mse")` (default for backwards compat) and
  `loss="anisotropic"` with optional `eta=` (default 4.0).

**Validation.**

- Recall@1 on Deep1M improves over MSE-loss clostera at the same `M, Ks`.
- Retrieval-style metrics on Glove-100 (cosine) improve.
- MSE itself may *worsen* slightly — this is expected and correct.

### 4.4 SOAR spilling assignments

**Motivation.** Once 4.3 is in, SOAR is a small additional change with a
disproportionate quality win for downstream search consumers. SOAR assigns
each point to its top-`s` centers (`s = 2` is canonical) where the secondary
center is chosen to *minimize a modified loss that encourages the secondary
residual to be orthogonal to the primary residual*. The per-vector cost
roughly doubles but recall at fixed search cost improves materially.

**Implementation.**

- Extend the `labels` output to optionally be `(N, s)` instead of `(N,)`.
  Default `s = 1` for back-compat.
- Add `Clusterer(spill=2, spill_lambda=1.0)`. The `spill_lambda` is the
  weight on the orthogonality penalty.
- Centroid update: when computing the new `c_k`, weight each contribution
  `x_i` by its assignment rank: weight 1 if `x_i` has `c_k` as primary, weight
  `1 / (1 + spill_lambda)` if secondary. Keep this as a knob.
- Assignment step: do the standard top-1 assignment with the AVQ loss, then
  for each point pick the secondary cluster as
  `argmin_{k ≠ a_i} L_AVQ(x_i, c_k) + λ · |⟨r_primary, r_k⟩|² / ||r_primary||²`.

**Validation.**

- Used as IVF coarse quantizer on Deep10M (build IVF list = clostera primary
  cluster ∪ secondary), Recall@10 at fixed `nprobe` matches FAISS IVF
  configurations within 2 %.

### 4.5 k-means|| seeding

**Motivation.** Replace the deterministic farthest-first seeding in PQ-code
space with k-means||. Same `O(log K)` competitive guarantee as k-means++,
parallelizes naturally over Rayon, robust against pathological seed picks
that farthest-first produces on bimodal data.

**Implementation.**

- New `src/init/kmeans_pp_parallel.rs`.
- Algorithm: `r = 5` rounds, oversample factor `ℓ = 2 * K`. In each round,
  draw a sample of size `ℓ` from the empirical distribution proportional to
  `D²(x, current_centers)`, in parallel. After `r` rounds, recluster the
  ~`ℓ * r` candidate centers down to `K` using weighted k-means++.
- Distances are the PQ-domain LUT-add distances already implemented.
- Make this the default. Keep `init = "farthest_first"` as an option.

**Validation.**

- Final inertia at convergence on Deep1M ≤ farthest-first by ≥ 2 % across
  10 seeds.
- Convergence in ≤ same number of Lloyd iterations.

### 4.6 Two-level / hierarchical PQ k-means for large K

**Motivation.** clostera is currently single-level Lloyd. For `K ≥ 4096`
(common when clostera output is used as IVF coarse quantizer), single-level
assignment dominates. FAISS uses a hierarchical strategy: train a top-level
Kmeans with `K_top = sqrt(K)`, then per-bucket Kmeans with the same `K_top`.
Optionally route assignments through the top level at inference time.

**Implementation.**

- New `Clusterer(hierarchy="auto" | "two_level" | "off")`. Default `auto`:
  enable when `K ≥ 1024`.
- Trained as: top-level k-means in PQ space with `K_top ≈ sqrt(K)`;
  per-bucket k-means with `K / K_top` centers each.
- At assignment time, optionally use the top level as a probabilistic prefix
  filter (probe top `nprobe_top` buckets) — but this is opt-in, default off
  for parity with current single-level behaviour.

**Validation.**

- For `K = 16384`, total fit time on 10M × 2048 drops ≥ 5×.
- Inertia within 1 % of single-level fit.

### 4.7 Polysemous Hamming prefilter for assignment

**Motivation.** Polysemous codes (FAISS) order PQ codes within each
sub-codebook so that codes with small Hamming distance correspond to
neighboring centroids. This means a cheap popcount-based Hamming prefilter
can prune candidate centers before doing the full LUT-add distance.

**Implementation.**

- During PQ codebook training, after each subspace k-means, run a
  small TSP-like reordering (FAISS does it via a "polysemous training" pass
  that minimizes the Hamming-vs-Euclidean discrepancy on cluster pairs).
- At assignment time, for each `(query_lut, candidate_centers)` pair, run a
  Hamming prefilter that drops candidates with `popcnt(LUT_hamming_code XOR
  query_hamming_code) > τ`.
- Tune `τ` per dataset; expose as `polysemous_ht: Option<usize>`.

**Validation.**

- 1.3–2× cluster-time speedup at `K ≥ 256` with negligible recall change.

---

## 5. Tier 2 — New capabilities (Weeks 8–16)

These open use cases clostera does not currently address.

### 5.1 RaBitQ as an alternative codec

**Motivation.** RaBitQ (SIGMOD 2024, now an Index in FAISS) gives 1-bit
quantization with a theoretical error bound, ~32× compression vs PQ, and
SIMD-friendly bitwise distance computation. For very large `N` (billion
scale) where memory is the bottleneck, RaBitQ + IVF is now the FAISS-recommended
path. clostera's "billion-scale on one machine" pitch demands a RaBitQ option.

**Implementation.**

- New `src/codec/rabitq.rs`. The crate `rabitq-rs` (MIT) is a feature-complete
  Rust port — vendor or depend on it under a `rabitq` cargo feature.
- New `Clusterer(codec="pq" | "opq" | "rabitq")` knob; default stays `opq`.
- Cluster assignment in RaBitQ codec uses the same SIMD bitwise distance loop
  that `rabitq-rs` implements.
- Document the trade-off: RaBitQ codes are smaller and faster but
  reconstruction MSE is higher than PQ8; the typical use is "RaBitQ for
  candidate generation, raw vectors for re-rank".

**Validation.**

- At 32× compression, recall@10 on Deep1M ≥ 0.95 of FAISS IVFRaBitQ.

### 5.2 Additive-quantizer encoder (RQ / LSQ)

**Motivation.** Additive quantization (Residual Quantizer, Local Search
Quantizer) reaches lower MSE than PQ at the same code length. FAISS exposes
`IndexResidualQuantizer`, `IndexLocalSearchQuantizer`, and the corresponding
IVF variants. Clostera should expose a similar choice for users who want
better fidelity than PQ8/OPQ but cannot afford raw float storage.

**Implementation.**

- New `src/codec/residual.rs` implementing residual quantization with
  beam-search encoding (parameter `max_beam_size`, default 5, like FAISS).
- New `src/codec/lsq.rs` implementing LSQ++ (Martinez et al., ECCV 2018).
  This is significantly more code; use FAISS's `LocalSearchQuantizer` and
  Martinez's reference implementation as guides.
- Wire both behind the `codec=` knob from 5.1.

**Validation.**

- At 64-bit codes, RQ MSE on Deep1M improves ≥ 30 % over PQ8 at the same code
  length (matches FAISS published numbers).

### 5.3 Optional re-rank against raw vectors

**Motivation.** Standard FAISS pattern: candidate-generate with compressed
codes, re-rank with raw vectors when memory permits. For `Clusterer.predict`
on out-of-sample vectors, allow a "verify" stage that computes the exact L2
distance to the top-`r` candidate centers using the raw float centroid (not
the PQ reconstruction), and re-ranks.

**Implementation.**

- `Clusterer.predict(x, refine_top_r=10, refine_with_raw=True)`.
- Requires keeping `centroids_raw_: Array2<f32>` of shape `(K, D)` alongside
  the PQ-encoded centroids. Memory cost: `K * D * 4` bytes — typically
  negligible.

**Validation.**

- Recall@1 with `refine_top_r=10` matches the brute-force float k-means
  oracle within 0.1 %.

### 5.4 Apple AMX path for OPQ rotation GEMM

**Motivation.** On Apple Silicon, the Accelerate framework's `cblas_sgemm`
dispatches to AMX (the matrix engine) automatically. Clostera currently
links OpenBLAS, which does not. For the OPQ rotation GEMM specifically,
switching to Accelerate on macOS gives 4–8× over the OpenBLAS NEON path.

**Implementation.**

- Add a `accelerate-system` cargo feature (mac-only) that wires
  `ndarray-linalg` to Accelerate via the
  [`accelerate-src`](https://crates.io/crates/accelerate-src) crate.
- Auto-enable in the macOS release wheels in `.github/workflows/release.yml`.

**Validation.**

- OPQ rotation iteration on M3 drops by ≥ 4× vs the current macOS arm64 wheel.

---

## 6. Tier 3 — Speculative / research

Pursue only after Tier 0–2 land. Each is a multi-week research spike.

### 6.1 Learned rotation via Stiefel-manifold optimization

Replace OPQ's SVD-based rotation update with Riemannian gradient descent on
the Stiefel manifold (the manifold of orthogonal matrices). This is what
SpinQuant does for LLM quantization; the same machinery applies to OPQ.
Potential wins: rotation that explicitly co-trains with the score-aware loss
from 4.3, instead of being trained separately under MSE.

### 6.2 Score-aware codebook training inside SOAR

The current SOAR (4.4) only modifies cluster *assignment*. A natural next
step is to use the SOAR loss inside per-subspace k-means as well, jointly
optimizing primary + secondary residual orthogonality. ScaNN does not do
this in its public release; it is an open research direction.

### 6.3 Mini-batch / streaming k-means for true online clustering

For workloads where new vectors arrive continuously (the recsys / behavioral
data audience clostera targets), a Sculley-style mini-batch update with a
slow-moving reservoir could replace full Lloyd. This is closer to a new
product than a perf change, but it fits the "billion-scale, single machine"
positioning.

### 6.4 Polysemous-meets-FastScan

FAISS does not currently combine polysemous filtering with PQ4-FastScan
because the layouts conflict. A unified layout (André et al.'s "irregular PQ"
plus a polysemous reorder of the 4-bit codebooks) is plausible and could give
another 1.5× on top of FastScan. Open research.

---

## 7. Cross-cutting concerns

### 7.1 Backwards compatibility and feature flags

Every new behaviour must be either:

- additive (new optional argument, default = current behaviour), or
- gated behind a SemVer-major bump.

In particular, **default rotation kind**, **default `M`**, and **default
init** are user-visible behaviour changes. Either:

(a) ship them as `clostera 2.0.0` with a clear migration note, or
(b) gate them behind `Clusterer(modern_defaults=True)` for one minor version,
flip the default in the next major.

(b) is recommended — it gives downstream users one release to opt in.

### 7.2 Determinism

Every new path **must** be deterministic given a seed. This includes:

- `k-means||` random sampling: drive entirely from `ChaCha20Rng(seed)`, never
  from `thread_rng`.
- Rayon parallel reductions: order-sensitive (floating-point summation is
  non-associative). Use the existing pattern in clostera's BLAS path —
  pre-partition into deterministic chunks per thread, reduce in chunk order,
  not arrival order.
- FastScan int8/int16 LUT quantization: deterministic given `(query, codebook)`.

The `tests/quality_stability.rs` harness from 2.3 enforces this.

### 7.3 SIMD dispatch

Adopt the FAISS `FAISS_OPT_LEVEL` pattern:

- Env var `CLOSTERA_OPT_LEVEL`, values `auto | scalar | sse4 | avx2 | avx512 |
  avx512_spr | neon`.
- Default `auto`: probe at startup with `is_x86_feature_detected!` /
  `std::arch::is_aarch64_feature_detected!`, pick highest available.
- Gate AVX-512 paths behind the explicit setting on older Intel, where
  downclocking still hurts; on Sapphire Rapids and Zen4 the downclock is
  effectively gone — keep this gate revisitable.

### 7.4 Out-of-core path

All new kernels must be compatible with the existing parquet streaming +
memmap-spilled codes contract. In practice this means:

- FastScan blocks of 32 vectors are formed *during* parquet streaming, not
  by re-reading the codes file.
- The PQ8 → PQ4 collapse from 4.1 happens once at codec-build time and the
  collapsed assignment codes are spilled alongside the storage codes.
- Hamerly bounds (`ub`, `lb`) are kept in RAM only for `N ≤ max_ram_bytes /
  16`; for larger N, fall back to plain Lloyd. Document this.

### 7.5 CI and benchmark gates

Add the following CI jobs:

1. `cargo test --release` (existing).
2. `cargo bench --bench core_bench -- --baseline=main` — fail on > 10 %
   regression.
3. `python scripts/benchmark_real.py --quick` on SIFT100K — fail on Recall@10
   regression > 1 %.
4. Stability harness on Deep100K (subset) — fail on ARI < 0.95 between
   consecutive seeds.
5. Wheel size delta — fail if any wheel grows by > 25 % vs `main`.
6. Determinism: run `Clusterer.fit_transform` twice with the same seed in CI
   and assert bit-equal labels and centroids.

---

## 8. File-level map for the agent

The repository structure visible in the README is:

```
clostera/
├── benches/
├── benchmarks/results/
├── docs/assets/
├── notebooks/
├── python/clostera/
├── scripts/
├── src/
├── tests/
└── vendor/openblas-build/
```

For each tier, the expected new / changed source files:

**Tier 0**
- `src/rotation/{mod,fht,learned_dense,identity}.rs` (new)
- `src/encoder/opq.rs` (modify: subsample, dispatch to rotator trait)
- `src/encoder/pq.rs` (modify: GEMM-trick distance, LUT reuse)
- `src/auto_k.rs` or wherever auto-K lives (modify: BIC fix or gate)
- `python/clostera/__init__.py` and `python/clostera/clusterer.py`
  (expose new knobs)

**Tier 1**
- `src/fastscan/{mod,x86_avx2,x86_avx512,aarch64_neon,scalar,layout,quantize_lut}.rs` (new)
- `src/clusterer/pqkmeans.rs` (modify: Hamerly + Yinyang)
- `src/loss.rs` (new: MSE + Anisotropic loss)
- `src/init/{mod,farthest_first,kmeans_pp_parallel}.rs` (new module)
- `src/clusterer/spill.rs` (new: SOAR)
- `src/clusterer/hierarchy.rs` (new: two-level)
- `src/codec/polysemous.rs` (new: polysemous reorder + Hamming prefilter)

**Tier 2**
- `src/codec/{mod,pq,opq,rabitq,residual,lsq}.rs` (refactor existing pq/opq
  into a `codec` module, add new variants)
- `src/refine.rs` (new: raw-vector re-rank)
- `Cargo.toml`: add `accelerate-system` feature, add `rabitq-rs` optional dep

**Cross-cutting**
- `src/dispatch.rs` (new: `CLOSTERA_OPT_LEVEL` runtime dispatch)
- `tests/quality_stability.rs` (new)
- `tests/determinism.rs` (new)
- `scripts/benchmark_real.py` (new)
- `benches/core_bench.rs` (extend with FastScan and Hamerly micro-benchmarks)
- `.github/workflows/ci.yml` (extend with the 6 CI gates from 7.5)

Final file count delta: roughly +25 source files, +5 benchmark files, +3 CI
jobs. None should exceed ~600 lines individually; the FastScan AVX2 kernel is
the largest single file and should still fit in 500 lines with comments.

---

## 9. Suggested PR sequencing

A workable order, each row is one PR:

1. Phase 0: real-world benchmark suite (no algorithm change).
2. Phase 0: profiling + stability harness.
3. Tier 0: GEMM-trick sub-codebook k-means (rewrite, no behaviour change).
4. Tier 0: LUT reuse across Lloyd iterations.
5. Tier 0: `lookup_table_bytes` default + verbose reporting.
6. Tier 0: BIC fix or gate.
7. Tier 0: OPQ training sample bound.
8. Tier 0: FHT-Kac rotator behind `rotation="fht_kac"`, opt-in.
9. Tier 0: flip default `num_subquantizers` heuristic (gated behind
   `modern_defaults=True`).
10. Tier 1: PQ4-FastScan kernel — scalar reference first, then NEON, then
    AVX2, then AVX-512 in three sub-PRs.
11. Tier 1: Hamerly bounds.
12. Tier 1: Yinyang option.
13. Tier 1: anisotropic loss (assignment only).
14. Tier 1: anisotropic loss (centroid update).
15. Tier 1: SOAR spilling.
16. Tier 1: k-means|| seeding.
17. Tier 1: hierarchical / two-level k-means.
18. Tier 1: polysemous prefilter.
19. Tier 2: codec refactor (pq/opq/rabitq/rq/lsq behind a single trait).
20. Tier 2: RaBitQ codec.
21. Tier 2: residual quantizer.
22. Tier 2: LSQ++.
23. Tier 2: raw-vector re-rank in `predict`.
24. Tier 2: Apple Accelerate path.
25. Major version bump: flip `modern_defaults` to true, document migration.

Roughly 14–18 weeks of one senior engineer, or 8–10 weeks with two. Tier 3
items are open research and are not on this critical path.

---

## 10. Acceptance criteria for "we have caught up to FAISS"

The deliverable to declare success on the original goal — "stop being equal
or sub-par to FAISS clustering" — is a single benchmark table, committed to
`benchmarks/results/parity-vs-faiss.json` and rendered into a plot in
`docs/assets/`, that on **Deep1M, SIFT1M, GIST1M, Glove-100, and OpenAI-1M**:

- `clostera-quality-modern` matches or beats FAISS `IndexIVFPQ + OPQ +
  Polysemous` on **Recall@10** at the same memory budget.
- `clostera-quality-modern` matches FAISS `IndexIVFPQFastScan` on
  **clustering wall-clock**, within 1.5×.
- `clostera-extreme-fast` is faster than `FAISS IndexIVFPQFastScan` on the
  same dataset, with Recall@10 within 5 %.
- All numbers are deterministic (twice-run identity).
- All wheels remain ≤ 25 MB.

Anything short of that is a partial success. Anything beating that on
Recall@10 + speed is a strong differentiator and worth top-billing in the
README.

---

## 11. Anti-goals — what *not* to do

- **Do not chase GPU kernels.** The project's pitch is "one machine, zero
  GPUs". Adding a CUDA path dilutes the value proposition and pulls in
  packaging complexity (CUDA wheels, driver compatibility) that contradicts
  the static-OpenBLAS, single-wheel philosophy.
- **Do not move to `unsafe` SIMD intrinsics throughout.** Keep `unsafe` to
  the leaf kernels in `src/fastscan/*` and the FHT butterfly. Everything else
  remains safe Rust.
- **Do not depend on a vector database.** clostera is a clustering library,
  not an index. Resist the temptation to bundle an HNSW or IVF query
  interface; that is a separate product. Expose the labels and centroids and
  let downstream users plug them into FAISS, hnswlib, ScaNN, or a new
  clostera-search sister crate.
- **Do not break the parquet / memmap streaming contract.** Some of the
  more aggressive ideas (e.g. RaBitQ with rotated query precomputation)
  require all-at-once access to the data; gate those behind explicit
  in-memory mode with a clear error on parquet input.
- **Do not regress determinism.** Every change above can be implemented
  deterministically. There is no "but it's faster non-deterministically"
  exception.

---

## 12. Closing notes

The shape of this roadmap is deliberately steep at the front and flat at the
back. The single highest-leverage item is **PQ4-FastScan + the OPQ rotation
swap to FHT** (4.1 + 3.1). Together they account for the bulk of the gap to
FAISS in both speed and quality, and they unblock the rest of Tier 1.
Anisotropic loss + SOAR (4.3 + 4.4) is the gap to ScaNN-quality on retrieval
benchmarks. Everything else is incremental.

Two sanity checks for the agent at every PR:

1. *Could FAISS or ScaNN do this differently?* If the answer is yes, the PR
   description must explain why clostera's choice is at least as good
   (usually: simpler, deterministic, no GPU, smaller wheel).
2. *Does the change survive being run on a parquet file too large for RAM?*
   If not, the change must be gated behind in-memory mode.

If both checks pass on every PR, clostera will end this roadmap as a
genuinely competitive, single-machine, GPU-free clustering library that
holds its own against FAISS and ScaNN on real workloads, not just synthetic
benchmarks.

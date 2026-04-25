# clostera — Supplemental research review (April 2026)

**Scope.** A focused second-pass review of *recent* large-scale clustering and IVF/k-means
literature, intended to surface what the previous analysis missed or under-weighted.
Companion document to `CLOSTERA_ROADMAP.md` (the "primary roadmap"). No re-statement
of items already covered there; this document is the **delta**.

**Date of literature cutoff for this pass:** April 2026.
**Time window emphasized:** mid-2024 → early 2026.

---

## 0. How this delta is organized

For each finding I give:

1. **What the paper actually shows** (1–3 sentences).
2. **Why it is relevant to clostera specifically** (single-machine, CPU-only, billion-scale,
   manylinux+macOS wheels, no GPU dependency, parquet/memmap streaming).
3. **What in the existing roadmap it changes** — promote, demote, replace, add new section,
   contradict an anti-goal, or update a default.
4. **Cost / risk / engineering notes.**

Findings are grouped into five themes that emerged from the second pass:

- **Theme A — Memory-hierarchy & IO-aware k-means kernels.** The single biggest blind spot
  of the original review: most 2024–2026 wins come from rewriting the *dataflow*, not the
  algorithm.
- **Theme B — Vertical / dimension-pruned distance computation.** PDX, ADSampling, BSA,
  Tribase, Panorama. Treated as ANN tricks in the primary roadmap but they are *more
  natural* for k-means assignment than for ANN search and the primary roadmap missed that.
- **Theme C — Quantizer modernization beyond RaBitQ.** Extended-RaBitQ, SymphonyQG,
  CoDEQ, Bachem-style coresets, Tribase angle inequalities.
- **Theme D — Adaptive / streaming clustering.** CrackIVF, DeDrift, online coresets.
- **Theme E — Hardware-truth correction.** AVX-512 on Zen 5, AVX-VNNI, vpopcnt, and how
  these shift the cost model the primary roadmap was written against.

Each theme ends with a **net-new roadmap recommendation** that updates the existing
PR sequence in §9 of the primary roadmap.

---

## Theme A — Memory-hierarchy & IO-aware k-means

### A.1 Flash-KMeans, FlashAssign and Sort-Inverse Update — the CPU lesson

**Paper.** Yang et al., *Flash-KMeans: Fast and Memory-Efficient Exact K-Means*,
arXiv:2603.09229, March 2026 (`svg-project/flash-kmeans`). Two innovations:

- **FlashAssign** — fuse distance computation with online argmin, never materialize the
  N × K distance matrix. IO drops from O(NK) to O(Nd + Kd). On H200 this alone moved a
  N=1M, K=8192 assignment step from 122.5 ms to 5.8 ms (~21× kernel-level).
- **Sort-Inverse Update** — replace per-token atomic scatters with argsort + segmented
  reduction, eliminating write contention. Atomic writes drop from O(Nd) to O((K + ⌈N/B⌉)d).

End-to-end 12.5–17.9× over FAISS on H200; 5.4× over fastkmeans (the AnswerDotAI Triton
implementation that itself beats FAISS by 4–5×).

**Why this is relevant to clostera even though it's a GPU paper.** The primary roadmap
captured the FastScan / register-LUT angle for the *PQ-code* assignment step but treated
the *exact* Lloyd loop (sub-codebook k-means and OPQ training) as a place where BLAS GEMM
+ argmin via ndarray was good enough. That is wrong on modern CPUs for the same memory-
hierarchy reason Flash-KMeans identifies: with K = 256 and d ∈ {16, 32}, the N × K matrix
is small enough that materializing it should fit in L2, but ndarray's GEMM-then-argmin
materializes through L3/RAM unless you fuse. The CPU version of FlashAssign is just a
register-blocked tiled loop with running min/argmin — but Rust + ndarray + rayon + BLAS
absolutely does not do that automatically. The primary roadmap's §3.3 "GEMM-trick"
recommendation is *strictly weaker* than this.

**Roadmap delta.**
- **Promote** §3.3 from "GEMM-trick" to **"FlashAssign-style fused distance + argmin"**
  for both (a) sub-codebook 256-way k-means in PQ training and (b) the OPQ Procrustes loop
  if it does centroid assignment. Drop the BLAS GEMM intermediate; tile centroids into
  L1, stream points through a register-blocked argmin, write one assignment back. This
  becomes a Tier 0 quick win that should land before FastScan.
- **Add** §3.X: Sort-Inverse centroid update for the rayon-parallel update step. Current
  clostera presumably uses per-thread accumulators with a final reduction (or worse,
  atomics on shared centroid sums); for K = 256 sub-codebooks this is fine, but for the
  *outer* IVF coarse quantizer with K in the millions, segment-reduction by argsort wins
  and avoids the K × T accumulator memory blow-up where T is thread count.
- **Anti-goal contradiction.** §11 of the primary roadmap implicitly says "stay close to
  numpy/ndarray idioms." Flash-KMeans makes the case that the idiomatic path is the wrong
  one for the inner loop. Loosen this anti-goal: idiomatic ndarray for outer scaffolding,
  hand-tiled SIMD kernels for the inner two loops.

**Engineering note.** This is a 2–3 week project. The kernel is ~150 lines per ISA
(AVX2, AVX-512, NEON). It needs the same `FAISS_OPT_LEVEL`-style runtime dispatch the
primary roadmap §7.3 already proposes.

### A.2 PDX — vertical layout for vectors

**Paper.** Kuffo, Krippner, Boncz, *PDX: A Data Layout for Vector Similarity Search*,
SIGMOD 2025 (`cwida/PDX`, arXiv:2503.04422). Stores blocks of N vectors dimension-by-
dimension (PAX-style). Key claims, verified on Intel SPR and Zen4:

- Beats SIMD-optimized horizontal kernels by **~40% on average using only auto-
  vectorized scalar code**. No intrinsics needed.
- Combined with ADSampling/BSA dimension pruning, restores those algorithms' benefit
  to **2–7×** (they otherwise *lose* to plain SIMD on horizontal layout).
- IVF `OpenAI/1536` at R@10 = 0.99 is **7.2× faster** than FAISS IVF.
- An IVF index over PDX is up to 13× faster than exhaustive PDX, even with mediocre
  clustering quality. PDX-BOND works on raw data without preprocessing.

**Why this is highly relevant to clostera and largely missed in the primary roadmap.**
clostera's storage contract is `ndarray::Array2<f32>` in standard `(N, D)` row-major
layout. Every distance computation in clostera — Lloyd assignment, OPQ training,
FastScan input pre-rotation — pays the horizontal-layout tax. The primary roadmap
acknowledged PDX *as a comparator* but did not promote it to a structural change.
That was a mistake. PDX is not a search-time optimization; it is a *data layout*
that makes every other optimization in the roadmap better:

- Lloyd assignment under PDX is *literally* FlashAssign at the source level — you
  walk the dataset dimension-by-dimension, accumulating partial squared distances
  in SIMD lanes, and the intermediate distance matrix is never materialized because
  each register lane already holds one vector's running distance.
- ADSampling and BSA become viable: for a dataset like OpenAI/1536, you can prune
  ~95% of distance dims at high recall, but only if data layout allows you to *not
  load* the unvisited dimensions. Horizontal layout reads all 1536 floats per vector
  whether you use them or not. PDX block layout does not.
- FastScan-PQ codes are *already* in PDX-like layout (M × ceil(N/32) × 16-entry
  shuffle blocks). PDX gives the raw-vector path the same property, which means the
  refinement pass and OPQ training stop being the bottleneck.

**Roadmap delta.**
- **New §4.X (Tier 1, high impact): PDX layout option for raw vectors.** Behind a
  feature flag `clostera::layout::PDX` initially. Block size = 64 vectors (matches
  PDX paper, fits AVX-512 well). Convert to horizontal at API boundary if the user
  expects ndarray semantics, or expose PDX directly via a typed wrapper.
- **Promote** §6.1 (Stiefel-manifold rotation) from speculative to Tier 2: Panorama
  (see B.4) makes this concrete and is in FAISS 1.12 mainline.
- **Update §2.1 benchmark suite** to *require* PDX-layout vs horizontal-layout
  comparison points, not just FAISS vs clostera. Without this, the team will not
  see the 40% headroom that's available before any algorithmic work.
- **Sequencing implication.** PDX should land *before* Hamerly bounds (§4.2). The
  bound logic is layout-agnostic but the speedup constant for any future bound-based
  pruning is ~2× larger when the underlying scan is PDX. Don't do bounds first and
  PDX second; do it the other way.

**Risks.** Two structural risks the primary roadmap did not surface:

1. **Update cost.** PDX block layout is awkward for incremental insert (you have to
   rewrite a block per insert). Clostera's parquet/memmap streaming makes this
   manageable: blocks are written immutably and only the head block is mutable. But
   the API contract changes — `add(&[Vector])` becomes "append to head block,
   possibly seal it."
2. **Memory layout coupling to PyO3.** Returning a PDX-layout array to numpy will
   require an explicit transpose. Numpy users expecting `array.shape == (N, D)`
   semantics need to trigger that transpose. Document this clearly; do not let it
   leak into hot paths.

### A.3 fastkmeans (AnswerDotAI) as the new "drop-in" benchmark target

**Project.** Clavié & Warner, `AnswerDotAI/fastkmeans`, 2025. Triton + PyTorch.
4–5× faster than FAISS GPU on a single GPU, two-dependency install (`torch`,
`numpy`). Sklearn-compatible `fit/predict` plus FAISS-style `train`. The README
explicitly motivates itself as "FAISS without the conda hell," which matches
clostera's own positioning.

**Why this matters.** It changes the competitive landscape clostera should benchmark
against. Not against FAISS-CPU only, but against:
- FAISS-CPU (incumbent),
- FAISS-GPU + cuVS (NVIDIA's IVF-PQ via Faiss 1.10+),
- fastkmeans (single GPU, easy install),
- PDX / PDXearch (CPU, easy install),
- clostera (CPU, manylinux wheels, no GPU dep).

**Roadmap delta.**
- **Update §2.1** to add fastkmeans and PDXearch alongside FAISS in the benchmark
  matrix. Without these, "we caught up to FAISS" is a much weaker claim than
  "we are competitive on CPU with fastkmeans on GPU at moderate sizes," which is
  the actual question the user community will ask.
- **Update §10 acceptance criteria.** Add: clostera CPU within 3× of fastkmeans Triton
  GPU at N = 10M, D = 768, K = 4096. (This is a stretch goal but achievable with
  PDX + FlashAssign + FastScan on a 64-core EPYC.)

---

## Theme B — Vertical / dimension-pruned distance computation

### B.1 ADSampling and BSA — the algorithms that motivated PDX

**Papers.**
- Gao & Long, *High-Dimensional Approximate Nearest Neighbor Search: with Reliable
  and Efficient Distance Comparison Operations*, SIGMOD 2023 (ADSampling).
- Yang et al., *Effective and General Distance Computation for Approximate Nearest
  Neighbor Search*, ICDE 2025 (BSA — replaces ADSampling's random projection with
  a learned PCA projection for tighter bounds).

ADSampling random-projects the dataset, then for each query computes the partial
distance after the first Δd dimensions and *rejects* the candidate if the partial
exceeds the current k-th-best distance bound (with a probabilistic hoeffding-style
bound). 5.6× IVF speedup, 2.6× HNSW speedup, ~2% recall loss in the published
operating points. BSA tightens the bound 2–3× by using PCA instead of random
projection.

**Why this matters for k-means assignment, not just ANN.** This is the part the
primary roadmap missed entirely. ADSampling/BSA are presented as ANN-search tricks,
but the *exact same* idea works for the **assignment step of Lloyd's algorithm**:

- Pre-rotate centroids and points with a random/PCA matrix once at start of Lloyd.
- For each point, accumulate squared distance to each centroid dim-by-dim.
- After Δd dims, prune the centroids whose partial distance already exceeds a bound
  on the running best.
- For Lloyd specifically the bound is even tighter than for ANN: in steady state
  after a few iterations, most points stay in their cluster, so the running best
  is almost always the previous-iteration assignment. ADSampling becomes *anytime*
  k-means assignment — you stop the moment you can prove the assignment didn't
  change.

**Quantitative expectation for clostera.** Combining (a) PDX layout, (b) ADSampling/
BSA partial distance, and (c) Hamerly's "did the assignment change?" bound, the
inner loop on a stable Lloyd iteration scans ~5–15% of dimensions for ~95% of points.
This is the regime where clostera's 25–30× headline speedup over `pqkmeans`
*plausibly extends* to a further 4–7× over FAISS-CPU on high-D embedding data
(OpenAI/1536, Cohere/1024).

**Roadmap delta.**
- **New §4.Y (Tier 1): ADSampling-style dimension pruning in Lloyd assignment.**
  Use BSA's PCA variant by default — the PCA matrix is learned once on the OPQ
  training subset and reused. Random projection variant retained for unit-test
  determinism.
- **Pair with §4.2 Hamerly.** Bound + dim-pruning is multiplicative: Hamerly skips
  *whole* distance computations to centers that haven't moved enough; ADSampling
  truncates the distance computations Hamerly didn't skip.
- **Implementation note.** Required on PDX layout. On horizontal layout, ADSampling
  on average loses to a plain AVX-512 SIMD scan because of bound-evaluation overhead
  (this is the actual finding of the PDX paper). So *do not* implement ADSampling
  before PDX. The order is: PDX → FlashAssign → ADSampling → Hamerly.

### B.2 Tribase — angle triangle inequalities (lossless pruning)

**Paper.** Xu et al., *Tribase: A Vector Data Query Engine for Reliable and Lossless
Pruning Compression using Triangle Inequalities*, SIGMOD 2025. Tsinghua/MADSys.

Two complementary pruning tricks the primary roadmap captured only partially:

- **Distance triangle inequality.** Standard. Already in primary roadmap §4.2.
- **Angle triangle inequality.** ∠AOC ≤ ∠AOB + ∠BOC. *This was missed.* For
  cosine-similarity workloads this is the right inequality and prunes much more
  aggressively than the L2 distance variant. Tribase combines both.

Combined with fine-grained sub-cluster indexing and edge-of-cluster neighbor
expansion, Tribase reports up to **10× over FAISS-CPU and prunes 99.4%** of
candidate distance computations on the high-recall regime — *lossless*. ADSampling
and similar prune ~95% but lose 2–3% recall; Tribase is lossless.

**Why this matters for clostera.** clostera's behavioral-embedding audience often
runs cosine workloads (audience embeddings, content embeddings, recommendation
embeddings). The L2 triangle inequality bounds the primary roadmap proposes
(Elkan/Hamerly/Yinyang) are the wrong inequalities for cosine.

**Roadmap delta.**
- **Update §4.2 Hamerly.** Implement *both* the L2-triangle and angle-triangle
  variants and dispatch by the metric. For cosine, the angle variant dominates;
  for L2, the distance variant dominates. This is a small implementation cost
  (separate bound update) for a real correctness/quality win on cosine.
- **New §4.Z: angle-triangle pruning at the IVF probe-list level**, not just at
  centroid level. This is Tribase's "fine-grained indexing" contribution and
  applies cleanly to clostera's two-level design proposed in §4.6.
- **Anti-goal flag.** Tribase's lossless pruning is the path to "FAISS quality,
  10× faster" — the actual user demand — and is a direct competitor to the
  ADSampling lossy approach. Run them as parallel options, default to lossless,
  expose lossy as `assignment_pruning="adsampling"` parameter.

### B.3 Panorama and Stiefel-manifold rotation

**Paper.** Ramani et al., *Panorama: Fast-Track Nearest Neighbors*, arXiv:2510.00566,
Oct 2025. **Now mainlined in FAISS 1.12 as IndexIVFFlatPanorama (PR #4606) and
PanoramaStats (PR #4628), Aug 2025.**

Two ideas, both relevant to clostera:

- **Accretive distance refinement.** Instead of computing full-D distances,
  accumulate dimension-by-dimension while maintaining a running lower bound on
  the true distance. Prune candidates whose lower bound exceeds the running k-th
  best. This is the *exact* ADSampling/BSA idea but with a deterministic bound,
  not a probabilistic one — i.e., lossless.
- **Learned data-adaptive Cayley orthogonal transform on the Stiefel manifold.**
  Compacts >90% of the L2 energy into the first half of dimensions. Combined with
  accretive refinement, this means most pruning happens after scanning <50% of
  dimensions.

**Why this matters and what changes in the roadmap.** The primary roadmap's §6.1
(Stiefel-manifold OPQ rotation) was speculative. **It is no longer speculative.**
Panorama is published, integrated into FAISS, and shows the exact-distance lossless
variant of dimension pruning that the user wants. The Cayley parameterization is
also numerically stable in single precision (relevant because clostera's OPQ uses
f32 throughout).

**Roadmap delta.**
- **Promote §6.1 to Tier 2 (concrete)**. Implementation: 200-line Cayley
  parameterization, train via Riemannian Adam on a sample of 100K vectors. Reuse
  same training set as OPQ.
- **New §5.X (Tier 2): IndexIVFFlatPanorama equivalent in clostera.** Once you have
  PDX layout (§A.2) + a learned orthogonal rotation (§6.1) + accretive refinement
  (§B.1), you have a clostera-native Panorama. Order it after PDX, after BSA, after
  Stiefel rotation.
- **Strategic note.** This is likely the highest-quality+lossless operating point
  available in 2026. SPANN-style spilling buys speedup at the cost of memory;
  RaBitQ buys speedup at the cost of recall; Panorama buys speedup *for free*.
  For a Rust library competing on quality, this should be the headline feature.

### B.4 Two ICDE/SIGMOD 2025 angles also missed

- **Yang et al. 2025 (ICDE)** — "Effective and General Distance Computation for
  ANN Search." This is BSA, but the paper also generalizes ADSampling-style
  pruning to inner-product and cosine, with closed-form bounds. Worth citing in
  §4.Y because clostera supports cosine.
- **Song, Wang, Yang, *Accelerating High-Dimensional ANN Search via Skipping
  Redundant Distance Computations*, SIGMOD 2026 (Proc. ACM Manag. Data 3:6).** The
  cluster-based variant of dimension pruning that combines Tribase's lossless
  property with ADSampling's per-dimension pruning. Recent enough that it is *not*
  in any open-source library yet — first-mover opportunity for clostera.

---

## Theme C — Quantizer modernization beyond RaBitQ

### C.1 Extended-RaBitQ — multi-bit, not just 1-bit

**Paper.** Gao, Gou, Xu, Yang, Long, Wong, *Practical and Asymptotically Optimal
Quantization of High-Dimensional Vectors in Euclidean Space for ANN Search*,
SIGMOD 2025 (`VectorDB-NTU/Extended-RaBitQ`, arXiv:2409.09913). Extends RaBitQ
from 1-bit-per-dim to **arbitrary B-bit-per-dim**, asymptotically optimal in the
space-error tradeoff, computationally indistinguishable from scalar quantization.

The 4-bit / 5-bit / 7-bit operating points reach **90% / 95% / 99% recall without
reranking** on standard benchmarks — i.e., you skip the refinement pass entirely.

**Adopted in production.** Elasticsearch and Lucene ship Extended-RaBitQ as "BBQ"
(Better Binary Quantization). ByteDance Volcengine ships it. Faiss 1.11 added
RaBitQ; Faiss 1.12 added RaBitQ FastScan and IVF-RaBitQ-FastScan.

**Why this matters.** The primary roadmap's §5.1 says "RaBitQ as an alternative
codec" and only describes the 1-bit version. That description is one paper out of
date. The 4-bit operating point is the one that matters for clostera's audience
(quality-sensitive workloads needing >90% recall without rerank).

**Roadmap delta.**
- **Replace §5.1.** "RaBitQ codec (Tier 2)" → "Extended-RaBitQ codec (Tier 2),
  default operating point 4-bit (R@10 ≈ 0.90), with 1-bit and 7-bit also exposed."
- **Update §0 reading list.** Add arXiv:2409.09913 alongside the original RaBitQ
  paper.
- **Implementation note.** The RaBitQ-Library (NTU/VectorDB) provides a reference
  C++ implementation under MIT-compatible license. Bind via FFI for the first
  iteration, port to native Rust when API is stable. Keep `rabitq-rs`'s
  FhtKacRotator for the rotation step (already in primary roadmap §3.1).

### C.2 SymphonyQG — quantization × graph synergy

**Paper.** Gou, Gao, Xu, Long, *SymphonyQG: Towards Symphonious Integration of
Quantization and Graph for Approximate Nearest Neighbor Search*, SIGMOD 2025.
NTU. Combines RaBitQ with a graph index (HNSW-style) where every neighbor's
RaBitQ code is stored in FastScan-friendly layout *adjacent to the source node*.
This eliminates random memory access during graph traversal.

State-of-the-art **query** performance for ANN search.

**Why this matters for clostera-the-clusterer, even though clostera is not a graph
index.** SymphonyQG's contribution is layout — the graph traversal pattern dictates
the encoding layout, not the other way around. For clostera, the analogous insight
is: the *Lloyd assignment* pattern dictates the centroid encoding layout. Specifically,
when assigning points to centroids in a hierarchical IVF (primary roadmap §4.6, two-
level), you traverse coarse → fine. Storing fine-cluster RaBitQ codes adjacent
to coarse-cluster centroid means a single cache line miss can cover the entire
fine-search step.

**Roadmap delta.**
- **Update §4.6 (two-level hierarchical PQ).** Specify the *layout*: each coarse
  cluster's fine centroids are stored contiguously in PDX block format, with
  Extended-RaBitQ codes for the fine centroids. This is the SymphonyQG layout
  applied to k-means.
- **Note.** This is a layout decision, not a new algorithm. Cost: 1 week of
  refactoring once §4.6 and §A.2 (PDX) are in.

### C.3 CoDEQ — drift-resilient quantization

**Paper.** *Quantization for Vector Search under Streaming Updates*, arXiv:2512.18335,
Dec 2025. Successor to DeDrift (ICCV 2023). Same spec: keep IVF + PQ working under
content drift without full reindex; ~100× cheaper than rebuild on the BigANN-100M-drift,
Deep-100M-drift, Text2Image-100M-drift benchmarks (constructed from the NeurIPS 2023
BigANN Streaming Track).

**Why this matters for clostera.** The clostera README emphasizes "behavioral data,
embeddings" — exactly the workload that drifts. The primary roadmap mentions DeDrift
in the research-pass summary but did not commit to a code-level change. CoDEQ is the
right reference: it specifies disk-IO costs (Figure 7 of the paper measures disk
reads per quantizer update), which is the metric clostera's parquet/memmap streaming
should match.

**Roadmap delta.**
- **New §5.X (Tier 2): CoDEQ-style quantizer update under streaming inserts/deletes.**
  Specifically: don't rebuild the IVF on `add()`. Maintain per-cluster running stats
  (count, mean drift, second-moment drift); when drift on a cluster exceeds a threshold,
  re-encode just that cluster's PQ residuals. Compose with §6.3 (mini-batch k-means).
- **Anti-goal note.** This is *the* feature that distinguishes clostera from FAISS-CPU
  for the behavioral-embeddings use case. FAISS does not have drift handling. clostera
  ships parquet/memmap streaming and a Clusterer abstraction; adding CoDEQ on top is
  the natural product story.

### C.4 Lightweight coresets and approximate k-means++

**Papers.** Bachem, Lucic, Krause, *Scalable k-Means Clustering via Lightweight
Coresets*, KDD 2018, arXiv:1702.08248; *Approximate k-Means++ in Sublinear Time*,
AAAI 2016. Both are "old" by the timeline of this review but were *not* mentioned
in the primary roadmap's training-sample treatment (§3.2 just says "subsample to
a bounded count").

Lightweight coresets differ from uniform random subsampling in two ways:

- They are *importance-weighted* (sensitivity sampling): each point's probability
  of being included is proportional to its squared distance from the mean of the
  full dataset, which is computable in one streaming pass.
- They give **multiplicative + additive error guarantees** (this is what makes
  them "lightweight" — strong coresets only give multiplicative).

For clostera specifically: a lightweight coreset of size m = O(k · d / ε²)
gives an ε-approximate k-means objective with the same theoretical guarantees as
training on the full dataset. For 10M × 2048 inputs and K = 256, m ≈ 50K is
sufficient — a 200× training-set reduction with provable quality, vs. the
heuristic "1M sample" the primary roadmap proposes.

**Approximate k-means++ in sublinear time.** D²-sampling with MCMC. Replaces
k-means++'s O(NKd) seeding with O((K log N)² · d) seeding. For K = 256, this
is roughly 100× cheaper than full k-means++ and with theoretical guarantees
that are within a logarithmic factor of the original.

**Roadmap delta.**
- **Replace §3.2** ("subsample OPQ training to a bounded sample"). Specifically,
  use Bachem 2018 lightweight coresets, not uniform sampling. Pseudocode is ~30
  lines of Rust, single streaming pass over the dataset, embarrassingly parallel.
- **Promote §4.5 k-means|| to use approximate k-means++ for the seeding step.**
  k-means|| is Bahmani 2012; approximate k-means++ is Bachem 2016. They compose.

---

## Theme D — Adaptive / streaming clustering

### D.1 CrackIVF — adaptive index from queries

**Paper.** Mageirakos, Wu, Alonso (ETH Zürich), *Cracking Vector Search Indexes*,
arXiv:2503.01823, VLDB 2025 (PVLDB 18:11, 3951-3964). Adapts the classic database-
cracking idea to ANN: start with brute-force, build cluster structure progressively
as queries arrive, eventually converge to an IVF-quality index.

Key result: **CrackIVF can answer >1M queries before competing approaches finish
building their index**, and reaches the same recall as up-front IVF after a workload-
dependent number of queries. **10–1000× faster initialization** depending on dataset
and query distribution.

**Why this matters for clostera-the-Clusterer-API.** clostera exposes `Clusterer`
with `fit/transform/fit_transform`. Today `fit` is a synchronous "build the whole
thing now" operation. CrackIVF says: **don't.** Defer cluster construction; let
`transform` (which is the assignment query) drive the construction adaptively.
For users who do `fit_transform` on a dataset and then never query again, the
amortized cost is the same. For users who do `fit` once and then run streaming
`transform` calls, total wall-clock improves dramatically.

**Roadmap delta.**
- **New §5.Y (Tier 2): CrackIVF-style adaptive `fit` mode.** Behind a flag
  `adaptive=True`. Default off (keeps current behavior). When on, `fit` returns
  in O(N log K) (just sorts the dataset into top-level partitions); the first
  several `transform` calls trigger sub-cluster refinement.
- **Anti-goal contradiction.** The primary roadmap §11 says "preserve determinism."
  CrackIVF, by construction, gives you different cluster structure depending on
  query workload. So adaptive mode breaks determinism by design. Document this:
  `adaptive=True` ⇒ non-deterministic; `adaptive=False` ⇒ deterministic. The
  former is the "production embedding service" mode; the latter is the "research
  reproducibility" mode.

### D.2 Tactic — k-means clustering inside LLM serving

**Paper.** Zhu et al., *Tactic: Adaptive Sparse Attention with Clustering and
Distribution Fitting for Long-Context LLMs*, arXiv:2502.12216, Feb 2025.

Why this is in the review: it's a *use case* for fast k-means inside LLM serving,
not a clustering algorithm per se. Tactic does k-means clustering on key vectors
during the *prefill* stage, with K = SeqLen / avg_cluster_size (typically a few
hundred to a few thousand), and uses the centroids during *decode* to estimate
attention scores. The clustering itself runs once per prefill.

**Why this matters for clostera.** This is the workload profile that makes a fast
single-machine CPU k-means *very valuable* in 2026: small N (sequence length, ~16K–
1M tokens), small K (a few hundred), high D (model hidden size, 4K–18K), runs on
the same machine that's serving the LLM, latency budget = a few ms. clostera could
position itself as "the prefill-time k-means kernel for sparse-attention LLM
serving" — an entirely separate market from the embedding-clustering market the
README currently describes.

**Roadmap delta.**
- **Add to §10 acceptance criteria:** clostera should be benchmarked at the small-N
  high-D operating point (N=64K, D=8192, K=512) with a ≤5 ms target. This is a
  *different* operating point from the bulk-clustering benchmarks in §2.1.
- **No code changes** — this is a positioning recommendation. The PDX/FlashAssign/
  ADSampling work also helps this regime.

### D.3 Mini-batch k-means revisited (still missed)

**Papers.**
- Newling & Fleuret, *Nested Mini-Batch K-Means*, arXiv:1602.02934, 2016.
- Zhu et al., *Staleness-Reduction Mini-Batch K-Means*, IEEE TNNLS 2024.

Newling 2016 combines Sculley mini-batch with Elkan bounds + nested batch reuse:
~100× faster convergence to within 1% of the empirical minimum vs. plain mini-batch.
Zhu 2024 adds staleness reduction: 40–130× faster convergence than mini-batch on
multicore CPU and many-core GPU, with 0.2–1.7% lower final loss.

**Why this still matters and was under-weighted.** The primary roadmap §6.3 lists
mini-batch as a Tier 3 speculative item and says "off by default for determinism."
That's right. But the *Tier-2* version of this is: **stochastic k-means as the
inner loop of streaming insert** in CoDEQ (§C.3). When you re-encode a drifted
cluster, you don't need to do a full Lloyd; a few mini-batch iterations on the
new points + warm-start from the old centroid converges in O(log) iterations,
which is what makes CoDEQ 100× faster than rebuild.

**Roadmap delta.**
- **Demote §6.3 from "speculative one-day option" to "internal building block for
  CoDEQ-style streaming."** Specifically, implement nested mini-batch (Newling 2016)
  as the *cluster-update primitive*, not as a user-facing alternative to Lloyd.
- **Document that user-facing API stays Lloyd** for determinism, but streaming
  insert uses mini-batch internally.

---

## Theme E — Hardware-truth correction

The primary roadmap was written with a CPU cost model that turns out to be wrong on
two recent platforms.

### E.1 AMD Zen 5 — native 4 × 512-bit datapath

**Source.** Numberworld (Mysticial), *Zen5's AVX512 Teardown*, Aug 2024.

Zen 5 is the **first desktop processor with 4 × 512-bit native execution throughput**.
Zen 4 was 256-bit double-pumped; Zen 5 is fully native 512-bit. Important consequences:

- 256-bit AVX2 code on Zen 5 is "use it or lose it" — the upper 256 bits of every
  AVX-512 register is wasted unless you use 512-bit instructions.
- Single-threaded AVX-512 throughput on Zen 5 is roughly *double* what it was on
  Zen 4. K-means assignment is a primary beneficiary because it's bandwidth-bound
  on small-K big-D workloads.
- Some 1-cycle-latency SIMD instructions effectively become 2-cycle on Zen 5 due
  to a hazard. Code needs minimum 8-way ILP to saturate Zen 5 vs. 2-way on prior
  AVX-512 implementations.

**Why this matters for clostera.** The primary roadmap §7.3 says "SIMD dispatch via
runtime detection," which is correct. But the *target* matters: AVX2 generic + AVX-512
specialized covers Intel SPR and Zen 5; what should be the default on a Zen 5 desktop?
The answer is unambiguously AVX-512, including for code that currently uses
AVX2-friendly loop shapes.

**Roadmap delta.**
- **Update §7.3.** Add explicit Zen 5 target. Default ISA at runtime should be
  AVX-512 if `vpopcntdq` and `avx512vbmi` are available (these select Zen 4+ /
  Sapphire Rapids+).
- **Loop shape note.** Hand-tuned kernels need 8-way ILP for Zen 5. This means
  unrolling the FlashAssign inner loop by 8 centroids at a time (each with its
  own 512-bit accumulator), not by 4. Add this to the FlashAssign implementation
  plan.

### E.2 AVX-512 BBQ / Hamming popcount

**Source.** OpenSearch / Faiss `avx512_spr` arch mode (`_mm512_popcnt_epi64`),
Faiss 1.11 PR #4020 (April 2025), and OpenSearch May 2025 binary-vector benchmarks
showing 10% indexing/search improvement.

The relevant detail for clostera: if the codec is RaBitQ (1-bit) or polysemous
prefilter (Hamming), `_mm512_popcnt_epi64` gives ~2× over the AVX2 Mula popcount
on Zen 4+ and SPR+. clostera's `polysemous prefilter` (§4.7) and RaBitQ (§5.1)
both depend on this.

**Roadmap delta.**
- **Update §4.7 and §5.1** to specify `vpopcnt` as the target instruction, with
  AVX2 Mula fallback. ~50 lines of conditional intrinsics each.

### E.3 Apple AMX is real but more limited than the roadmap implied

**Status.** Apple AMX is a private ISA accessed via Accelerate.framework. The
primary roadmap §5.4 proposes an "Apple AMX path for OPQ rotation GEMM." This is
correct for OPQ rotation (a 1024×1024 GEMM saturates AMX nicely). It is *not* a
useful target for the inner Lloyd loop — AMX is GEMM-shaped, while Lloyd is reduce-
argmin-shaped. The Apple-specific win is exactly where the primary roadmap put it
(rotation), not anywhere else.

**Roadmap delta.**
- **Confirm §5.4 scope.** Apple AMX only for the rotation/Procrustes step. The
  inner Lloyd loop on Apple Silicon should use NEON SVE2 with the same FlashAssign
  pattern as x86. This was implicit in the primary roadmap; making it explicit
  prevents misallocation of engineering effort.

---

## Net-new roadmap recommendations (additions to §9 PR sequence)

This is the consolidated PR-sequence delta. Insert these items into the existing
25-PR sequence in the primary roadmap, in this order:

| # | Title | Tier | Theme | Insert after primary roadmap PR |
|---|-------|------|-------|--------------------------------|
| N1 | PDX vertical layout (feature-flag) | 1 | A | PR #6 (BIC fix) |
| N2 | FlashAssign-style fused distance + argmin (replaces §3.3 GEMM-trick) | 0 | A | Replaces PR #3 |
| N3 | Sort-Inverse centroid update for IVF coarse quantizer (>1M centroids) | 1 | A | After PR #15 |
| N4 | Lightweight coresets (Bachem 2018) for OPQ training (replaces §3.2) | 0 | C | Replaces PR #2 |
| N5 | Approximate k-means++ MCMC seeding (extends §4.5) | 1 | C | Bundled with PR #14 |
| N6 | Extended-RaBitQ codec, 4-bit default (replaces §5.1) | 2 | C | Replaces PR #18 |
| N7 | ADSampling/BSA dimension pruning under PDX | 1 | B | After N1 + Hamerly |
| N8 | Tribase angle-triangle inequality for cosine | 1 | B | Bundled with PR #11 (Hamerly) |
| N9 | Stiefel-manifold Cayley rotation (promotes §6.1 to Tier 2) | 2 | B | After N1 |
| N10 | Panorama-style accretive refinement on PDX | 2 | B | After N7 + N9 |
| N11 | CoDEQ-style quantizer update for streaming inserts | 2 | C | After PR #20 |
| N12 | CrackIVF-style `adaptive=True` mode | 2 | D | After N11 |
| N13 | Nested mini-batch k-means as CoDEQ inner loop (re-scopes §6.3) | 2 | D | Bundled with N11 |
| N14 | LLM-prefill operating point added to acceptance criteria | — | D | Test-suite PR |
| N15 | Zen 5 + `_mm512_popcnt_epi64` runtime dispatch additions | — | E | Bundled with PR #19 |

Net effect: **15 additional PRs**, of which 6 are *replacements* for existing items.
Real-time addition is ~9 PRs ≈ 6–8 weeks of additional work. This puts the total
roadmap at ~22–26 weeks instead of the original 14–18.

---

## Updated reading list (additions to §0 of primary roadmap)

Newly recommended (papers and code repos not in the previous reading list, ordered
by how essential they are to the next code change you'd make):

1. **Yang et al., *Flash-KMeans***, arXiv:2603.09229 (Mar 2026), `svg-project/flash-kmeans`.
   Read for the FlashAssign and Sort-Inverse Update kernel design. Apply to CPU.
2. **Kuffo, Krippner, Boncz, *PDX: A Data Layout for Vector Similarity Search***,
   SIGMOD 2025, `cwida/PDX`. Read for the layout; ignore the PDXearch ANN search
   parts on first pass.
3. **Gao, Long, *ADSampling***, SIGMOD 2023; **Yang et al., *BSA / DDC***, ICDE 2025.
   Read for the partial-distance + bound formalism. Apply to Lloyd assignment, not
   just to ANN.
4. **Xu et al., *Tribase***, SIGMOD 2025, MADSys/Tsinghua. Read for the angle-triangle
   inequality and the lossless-pruning argument.
5. **Ramani et al., *Panorama***, arXiv:2510.00566 (Oct 2025); **FAISS PR #4606
   (IndexIVFFlatPanorama)** + PR #4628 (PanoramaStats), Aug 2025. Read for the
   Cayley/Stiefel rotation and the accretive-refinement runtime.
6. **Gao et al., *Extended-RaBitQ***, SIGMOD 2025, arXiv:2409.09913,
   `VectorDB-NTU/Extended-RaBitQ`. Read for the multi-bit derivation and the
   without-rerank operating points.
7. **Gou et al., *SymphonyQG***, SIGMOD 2025, NTU. Read for the layout-driven
   integration of quantizer + index.
8. **arXiv:2512.18335, *CoDEQ — Quantization for Vector Search under Streaming
   Updates***, Dec 2025. Successor to Baranchuk-Douze, *DeDrift*, ICCV 2023. Read
   together as a pair.
9. **Mageirakos, Wu, Alonso, *Cracking Vector Search Indexes***, arXiv:2503.01823,
   VLDB 2025 (PVLDB 18:11). Read for adaptive-index design.
10. **Bachem, Lucic, Krause, *Scalable k-Means Clustering via Lightweight Coresets***,
    KDD 2018, arXiv:1702.08248; **Bachem et al., *Approximate k-Means++ in Sublinear
    Time***, AAAI 2016. Read together for sample-construction theory.
11. **Newling, Fleuret, *Nested Mini-Batch K-Means***, arXiv:1602.02934 (2016);
    **Zhu et al., *Staleness-Reduction Mini-Batch K-Means***, TNNLS 2024. Read for
    the streaming/online cluster-update inner loop.
12. **AnswerDotAI, `fastkmeans`** (Clavié & Warner 2025). Read the README and the
    Triton kernel for the modern "drop-in" replacement aesthetic. Use as a benchmark
    target.
13. **Gottesbüren et al., *Unleashing Graph Partitioning for Large-Scale ANNS***,
    PVLDB 18 (KaMinPar+kRt). Read if pursuing the SPANN-style coarse quantizer
    alternative; reports balanced graph partitioning beats k-means tree SPANN on
    SpaceV/SIFT1B.
14. **Spalding-Jamieson et al., *Scalable k-Means Clustering for Large k via Seeded
    Approximate Nearest-Neighbor Search***, arXiv:2502.06163, Feb 2025. Read if
    targeting K ≥ 10⁷.
15. **Zhu et al., *Tactic***, arXiv:2502.12216, Feb 2025. Read for the LLM-prefill
    use case (Theme D.2).
16. **Chen et al., *SPANN***, NeurIPS 2021 (closure clustering assignment with up-
    to-8-way spilling and balance constraints). Re-read if §4.4 SOAR is being
    implemented; SPANN's balance-constrained variant predates SOAR and may be
    the better match for clostera's balance-sensitive workloads.
17. **Schubert, Lang, Feher, *Accelerating Spherical k-Means***, arXiv:2107.04074
    (SISAP 2021); **Aoyama, Saito, *Accelerating Spherical K-Means Clustering for
    Large-Scale Sparse Document Data***, arXiv:2411.11300 (Nov 2024). Read if
    cosine support is a first-class feature.

---

## Summary of what the primary roadmap got wrong or missed

In one paragraph: the primary roadmap is correct in *what* to do (FastScan, FHT
rotator, Hamerly bounds, RaBitQ, SOAR) but incorrect in two structural ways the
2024–2026 literature has clarified.

**Structural correction 1.** The dominant axis of recent k-means/IVF speedups is not
algorithmic complexity but *memory hierarchy*. Flash-KMeans (FlashAssign + Sort-
Inverse) and PDX (vertical layout) are both pure dataflow rewrites — the
mathematics is identical to plain Lloyd. The primary roadmap treats memory layout
as an afterthought (§3.3 BLAS GEMM trick, §7.3 SIMD dispatch) when it should be
the *first* set of changes, before any bound-based or quantizer-based work. The
N-PR sequence above reorders accordingly: PDX + FlashAssign land in PR positions
2–3, before BIC-fix and FastScan.

**Structural correction 2.** Dimension pruning (ADSampling, BSA, Tribase, Panorama)
is the highest-quality, lowest-recall-cost speedup family of 2024–2025, and the
primary roadmap treats it as adjacent to clostera's scope ("an ANN trick"). It is
not. It is a Lloyd-assignment trick first, an ANN trick second, and the lossless
variant (Tribase + Panorama) gives FAISS-quality output 5–10× faster on the high-D
embedding workloads clostera targets. This should be the headline feature of the
v1.1 release, not a Tier-3 speculative item.

The other findings (Extended-RaBitQ, CoDEQ, CrackIVF, lightweight coresets,
Zen 5 SIMD) are smaller refinements that fit cleanly into the existing roadmap
structure.

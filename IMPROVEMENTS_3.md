# 🚀 clostera Engineering & Improvement Roadmap
**To:** Autonomous AI Coding Agent
**Objective:** Architecturally refactor and upgrade clostera (a Rust implementation of Product Quantization K-Means for massive datasets) to match or exceed the State-of-the-Art (SOTA) performance and clustering quality of C++ heavyweights like **Meta's FAISS** and **Google's ScaNN**.
## 1. Architectural Diagnosis: Why clostera Lags Behind
clostera is built upon the foundation of pqkmeans. While conceptually brilliant for compressing memory footprints (clustering directly in the compressed domain), it suffers from fundamental mathematical and hardware-utilization bottlenecks that modern vector libraries have solved.
If clostera is achieving sub-par results compared to FAISS, it is due to four critical legacy choices:
 1. **The SDC Double-Dip (Quality Loss):** Original pqkmeans uses Symmetric Distance Computation (SDC). It quantizes *both* the dataset and the K-Means centroids into PQ codes. This "double quantization" accumulates severe rounding errors at every iteration, trapping centroids in rigid lattice points and preventing convergence to true geometric cluster centers.
 2. **Isotropic Error Minimization (Quality Loss):** Standard PQ minimizes Mean Squared Error (L_2). For modern dense embeddings (LLMs, CLIP, Graph) relying on Cosine Similarity / Maximum Inner Product Search (MIPS), pure L_2 optimization destroys the vector's directional magnitude. Google's ScaNN solved this with Anisotropic Quantization.
 3. **Memory-Latency Bound Lookups (Speed Loss):** Standard 8-bit PQ fetches distances from a Look-Up Table (LUT) stored in RAM/L1 Cache (dist += lut[code]). This causes continuous L1 cache misses, stalling the CPU pipeline. FAISS circumvented this with **FastScan** (4-bit in-register SIMD lookups).
 4. **Subspace Variance Imbalance (Quality Loss):** PQ arbitrarily splits vectors into chunks. If variance is concentrated in the first few dimensions, the remaining subspaces are wasted. FAISS uses OPQ (Optimized Product Quantization) to mathematically balance variance before quantization.
## Phase 1: Overhauling Clustering Quality (Matching FAISS & ScaNN)
### Task 1.1: Shift from SDC to ADC in Lloyd's Loop
**The Problem:** Quantizing moving centroids limits their movement and introduces systemic geometric error.
**The Fix:**
 * **Instruction:** Refactor the K-Means state machine.
 * Keep the large-scale dataset compressed as PQ codes in memory (e.g., Vec<u8>).
 * Maintain the K cluster centroids as **exact floating-point (f32) vectors** during the E-M loop.
 * **Assignment Step (E-step):** At the start of each iteration, build a dynamic LUT of exact distances between the exact f32 centroids and the PQ codebook vectors. Assign the PQ-encoded data points to centroids using this exact-to-approximate Asymmetric Distance Computation (ADC) LUT.
### Task 1.2: Implement ScaNN's Anisotropic Vector Quantization (AVQ)
**The Problem:** Standard PQ penalizes all vector reconstruction errors equally. For dot-product/cosine similarity, angle preservation is vastly more important than magnitude preservation.
**The Fix:**
 * **Instruction:** Port Google ScaNN’s AVQ loss function into clostera's initial PQ codebook training phase.
 * Add a parameter to toggle distance metrics (L2 vs Cosine).
 * For Cosine, decompose the quantization error of a vector x into a component parallel to x (e_{\parallel}) and a component orthogonal to x (e_{\perp}).
 * Apply ScaNN's weighted loss function: \mathcal{L} = \|e_{\parallel}\|^2 + w \cdot \|e_{\perp}\|^2 (where w < 1). This forces the quantizer to heavily penalize errors that change the vector's direction.
### Task 1.3: Add Optimized Product Quantization (OPQ) Pre-Rotation
**The Problem:** Standard PQ loses information if subspace variance is unbalanced.
**The Fix:**
 * **Instruction:** Introduce an OPQ pre-processing step. Before training the PQ codebooks, compute an orthogonal rotation matrix R that balances the variance across all M sub-spaces.
 * Use the pure-Rust faer crate (the modern standard for Rust linear algebra). Iteratively apply Singular Value Decomposition (SVD) on the covariance matrix to alternate between updating R and the PQ centroids.
 * Rotate the dataset by R before quantization.
## Phase 2: Extreme Performance Engineering (Surpassing FAISS Speed)
### Task 2.1: Implement FAISS-Style "FastScan" (In-Register SIMD)
**The Problem:** Array-based LUT lookups (dist += lut[code]) defeat auto-vectorization and bottleneck on memory bandwidth.
**The Fix:**
 * **Instruction:** Introduce a **4-bit PQ mode** (b=4, 16 centroids per subspace) alongside the standard 8-bit mode.
 * Because 4-bit PQ only has 16 possible values, the *entire distance LUT fits into a single 128-bit or 256-bit SIMD register*.
 * Use core::arch::x86_64. Load the LUT into an AVX2 __m256i register.
 * Use the _mm256_shuffle_epi8 (pshufb instruction) to perform 32 distance lookups *simultaneously* in a single CPU cycle, bypassing L1 cache lookups entirely. Accumulate results horizontally using _mm256_adds_epu16.
### Task 2.2: Cache-Blocked Memory Layout (Structure-of-Arrays)
**The Problem:** If PQ codes are stored as an Array of Structs (AoS)—e.g., [vector1_codes, vector2_codes]—loading them into SIMD registers requires expensive and slow gather operations.
**The Fix:**
 * **Instruction:** Transpose the PQ codebook memory layout into a blocked Structure of Arrays (SoA). Store codes in interleaved blocks of 32 vectors (e.g., [subspace1_vecs1..32, subspace2_vecs1..32]). This allows SIMD registers to execute sequential loads (_mm256_loadu_si256), maximizing hardware prefetching.
### Task 2.3: False-Sharing-Free M-Step Accumulation
**The Problem:** Native Rust iterators using Mutexes or Atomics to update global centroids across threads cause catastrophic L1 cache-line bouncing (false sharing).
**The Fix:**
 * **Instruction:** Use rayon::par_chunks.
 * Provide each worker thread with a *thread-local* centroid accumulator grid.
 * **Crucial:** Ensure these thread-local accumulators are padded to 64 bytes (#[repr(align(64))]) to prevent false sharing.
 * Perform a single parallel reduction tree to sum the local accumulators into the global state at the end of the step.
### Task 2.4: Zero-Copy FFI for Parquet and NumPy
**The Problem:** Deserializing massive datasets from Python/Parquet into native Rust Vec<Vec<f32>> memory allocations will dominate the runtime profile.
**The Fix:**
 * **Instruction:** Use arrow-rs / arrow2 to read Parquet data directly as contiguous FixedSizeListArray memory buffers. Use PyArray (from numpy crate) in PyO3.
 * Strictly pass raw buffer slices (&[u8]) directly into the SIMD kernels. Ensure a strict zero-copy boundary to eliminate allocation overhead on ingress.
## Phase 3: Execution & PR Roadmap for the AI Agent
To execute this architecture successfully, progress through these 4 strictly gated Pull Requests (PRs). **Do not conflate features into a single commit.**
### 📍 PR 1: Core Layout & ADC Foundation (Quality Baseline)
 1. Write a Python benchmarking suite using pytest-benchmark on SIFT1M (L2) and GloVe-100 (Cosine). Establish baseline Silhouette scores and Wall-clock speed against faiss.Kmeans.
 2. Refactor clostera's KMeans::train loop to remove SDC.
 3. Ensure centroids are maintained as Vec<f32>, whilst the dataset remains Vec<u8> (PQ codes).
 4. Implement the ADC LUT generation at the start of the assignment step.
 * **Gate:** Clustering inertia on SIFT1M must now match FAISS within a 1% margin of error.
### 📍 PR 2: OPQ & ScaNN Anisotropic Loss (Quality Edge)
 1. Add faer dependency. Add an OPQ struct module with an SVD solver to compute the orthogonal matrix R.
 2. Abstract the PQ training implementation to support an Isotropic (L2) and Anisotropic (ScaNN) loss trait.
 3. Implement the mathematical projection separating e_{\parallel} and e_{\perp} for the Anisotropic loss function.
 * **Gate:** Benchmark against GLoVe-100. Validate that Anisotropic PQ yields a higher MIPS ranking accuracy/cluster purity than standard PQ.
### 📍 PR 3: The FastScan SIMD Engine (Performance Edge)
 1. Add the PQ4 (4-bit) encoder logic. Pack two 4-bit codes into a single u8.
 2. Implement the SoA memory transposition block logic.
 3. Drop into unsafe Rust. Write the core::arch SIMD kernels using _mm256_shuffle_epi8 for distance accumulations. Write a NEON fallback (vqtbl1q_u8) for ARM64 architectures.
 * **Gate:** Measure assignment step throughput. Must show a 5x–15x QPS throughput increase over the scalar 8-bit array-lookup code.
### 📍 PR 4: Thread-Local Rayon & Zero-Copy
 1. Replace atomic/mutex centroid updates with Rayon thread-local, cache-padded accumulators.
 2. Implement Arrow array references directly to the SIMD kernels.
 * **Gate:** Validate zero memory allocations during the E-step using profiling tools (dhat or valgrind). Peak RAM usage must equal the raw file size of the PQ dataset.
# clostera Hardening Plan

**Audience:** a coding agent with full repo write access.
**Goal:** turn clostera from "ambitious Rust rewrite with breathless prose" into "the credible second answer to FAISS for single-machine billion-scale vector clustering, with receipts."

This document tells you exactly what benchmarks to add, on what datasets, against what libraries, and how to rewrite the README so the project stops getting reflexively dismissed by anyone who's done this work before. Some swagger is allowed and even encouraged — but every superlative has to be cashed by a table.

---

## 1. Mission

Three deliverables. In priority order:

1. **A FAISS head-to-head benchmark suite.** Right now the repo's only baseline is `DwangoMediaVillage/pqkmeans`, an unmaintained 2017-era research reference. Beating it 20–30× tells the reader nothing they couldn't have predicted. The only baseline that matters is FAISS. Until FAISS appears in the tables, no claim about modernity, throughput, or quality is taken seriously.
2. **Quality benchmarks on labeled real-world embedding corpora.** Synthetic Gaussian/anisotropic/Student-t/block-mixed data that ships clusters with `purity = 1.0000` is a self-own. Use real labeled embedding datasets where purity, ARI, NMI, and V-measure are non-trivial.
3. **A genuine billion-vector run.** The tagline is "Billion scale vector clustering. One Machine. Zero GPUs." The largest run in the repo is 10M × 2048. That gap is the single most damaging credibility issue. Either run a full 1B-vector benchmark, or change the tagline. Do the former.

When all three land, the moth-and-spindle stuff can stay. Until then, it reads like compensation.

---

## 2. Scope: Establishing the Competitive Frontier

The README needs a short, sharp section that names every library a sophisticated reader might raise as an alternative, and says explicitly whether it's a contender or not. This kills the "have you considered X?" reflex on Hacker News, in code review, and on Twitter. Add this section to the README and link to a longer version in `docs/scope.md`.

### 2.1 The actual contender

- **FAISS** (Meta). `faiss.Kmeans`, `faiss.ProductQuantizer`, `faiss.OPQMatrix`, `faiss.IndexIVFPQ`. CPU paths are mature, BLAS-backed, threaded, and routinely used at billion scale on single boxes. **This is the comparison that matters. Every benchmark must include FAISS at matched parameters.**

### 2.2 Adjacent but out of scope (ANN search libraries, not clustering libraries)

These come up constantly and need to be dismissed precisely, not hand-waved away:

- **ScaNN** (Google) — partition-based ANN. Uses clustering internally for partition assignment, but exposes no `fit` / `predict` clustering API and no quality metrics.
- **hnswlib** — graph index, no clustering at all.
- **DiskANN** (Microsoft) — on-disk graph ANN, no clustering API.
- **Annoy** (Spotify) — random projection trees, no clustering API.
- **NMSLIB** — ANN search, no clustering API.
- **NGT** (Yahoo Japan) — ANN search, no clustering API.
- **SPTAG** (Microsoft) — ANN search, no clustering API.

State this directly in the README: *clostera is a clustering library. ANN libraries are not in scope, even when they cluster internally, because they don't expose that capability or measure clustering quality.*

### 2.3 Vector databases (downstream consumers, not contenders)

- **Milvus, Qdrant, Weaviate, Vespa, pgvector** — these wrap FAISS or similar index libraries. They are not the clustering implementation; they are consumers of one. Out of scope for benchmarking.

### 2.4 Doesn't scale to the target regime

- **scikit-learn `KMeans`** — won't run at 10M × 2048 in reasonable time.
- **scikit-learn `MiniBatchKMeans`** — *will* run, but no PQ, no OPQ, Python loop overhead, and effectively single-threaded for the assignment step. Include it as a sanity-check baseline at small scale (≤ 1M) and label it as such. Do not include it at billion scale; document why.
- **HDBSCAN, DBSCAN, OPTICS** — density-based, do not scale past low millions on high-dim data, fundamentally different problem.
- **BIRCH** — hierarchical, breaks down on high-dim.
- **Spectral, agglomerative** — cubic or worse, not in this regime.

### 2.5 Excluded by single-machine CPU constraint

- **RAPIDS cuML KMeans / cuVS** — GPU. Mention once. Out of scope by tagline.
- **Distributed: Spark MLlib, Dask-ML, Ray** — multi-machine. Out of scope by tagline.

### 2.6 The original `pqkmeans`

Keep it in the suite for historical continuity, but stop letting it carry the headline. Demote to a footnote-tier baseline.

---

## 3. Benchmark Track 1 — FAISS Head-to-Head

This is the most important addition. Without it, nothing else lands.

### 3.1 What to compare

Three FAISS configurations, each matched to the equivalent clostera mode:

| FAISS configuration | clostera counterpart | Purpose |
|---|---|---|
| `faiss.Kmeans(d, k, niter, seed, nredo=1)` with `gpu=False` | `Clusterer(k=K, metric=metric, algorithm="clostera-dense-exact-row")` | Apples-to-apples vanilla k-means at scale |
| `faiss.ProductQuantizer(d, M, nbits=log2(Ks))` train + assign in PQ space | `PQEncoder` + `PQKMeans` or `Clusterer(k=K, metric=metric, algorithm="clostera-fastest")` | PQ-space clustering, the original `pqkmeans` proposition |
| `faiss.OPQMatrix(d, M)` + `faiss.ProductQuantizer` train + assign | `OPQEncoder` + `OPQMeans` or an explicit OPQ-backed `Clusterer(k=K, metric=metric, algorithm=...)` | OPQ quality path |
| `faiss.IndexIVFPQ` training (centroids only, ignore search) | `Clusterer` for IVF-style centroid training | Optional: shows clostera's clustering applied to ANN-prep workflow |

### 3.2 Parameter matching protocol

Non-negotiable. Every benchmark row must hold these equal between FAISS and clostera:

- Number of clusters `K`
- Number of subquantizers `M`
- Codebook size `Ks` (i.e. `nbits = log2(Ks)`)
- Lloyd iterations
- Training row count
- Random seed (FAISS: `seed=`; clostera: `seed=`)
- Thread count: `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `RAYON_NUM_THREADS` all set to the same value, documented per run
- Input dtype (`float32`)
- Same input matrix bytes (load once, pass to both)

If the parameter spaces aren't 1:1 (e.g. FAISS expresses codebook size as `nbits`, clostera as `Ks`), document the mapping.

### 3.3 Metrics to report (every benchmark, every dataset, every scale)

**Speed:**
- Encoder train wall-clock (s)
- Encode wall-clock (s) + throughput (vectors/s)
- Cluster wall-clock (s)
- End-to-end wall-clock (s)
- Peak RSS (bytes) via `psutil.Process().memory_info().rss` sampled at 100 ms, or `/usr/bin/time -v`

**Quality:**
- Reconstruction MSE on a deterministic 32k holdout sample
- Inertia / WCSS in float space (decode codes back; same holdout)
- Final cluster count actually produced (some methods drop empty clusters — report it)

**Quality with labels** (only on labeled datasets, see Track 2):
- Purity
- Adjusted Rand Index (ARI)
- Normalized Mutual Information (NMI)
- V-measure (with homogeneity and completeness broken out)

**Robustness:**
- Median of ≥ 3 runs after a warm-up run that is discarded
- Report median, min, max, and inter-run standard deviation
- For any benchmark where the std exceeds 10% of the median, increase to 5 runs and document

### 3.4 Scale ladder

Run every dataset at every scale that fits the hardware. Don't cherry-pick the flattering one.

| Scale | Vectors | Use for |
|---|---|---|
| Small | 1M | Sanity, includes `MiniBatchKMeans` baseline |
| Medium | 10M | Replaces the current headline, now with FAISS in the table |
| Large | 100M | The honest middle of the road |
| **Billion** | **1B** | **The tagline. At least one must run at this scale.** |

### 3.5 Hardware disclosure block

Every JSON result file and every README table must include:

```
hardware:
  cpu_model: "AMD EPYC 7763 / Apple M3 Max / Intel i9-13900K / etc."
  physical_cores: 24
  logical_cores: 48
  ram_gb: 256
  ram_speed: "DDR4-3200 / DDR5-5600"
  storage: "NVMe Gen4 / SATA SSD"
  os: "Ubuntu 24.04 / macOS 15.0"
  blas_backend: "OpenBLAS 0.3.27 (static)"
  threads:
    blas: 24
    omp: 24
    rayon: 24
  cpu_governor: "performance"  # or document
  turbo_boost: "enabled / disabled"
  date_utc: "2026-04-25T14:00:00Z"
```

Without this block the benchmark is rejected.

---

## 4. Benchmark Track 2 — Labeled Real-World Embedding Corpora

Synthetic Gaussian/anisotropic/Student-t data with `purity = 1.0000` proves nothing. Add a real-data quality suite.

### 4.1 Required datasets

| Dataset | Vectors | Dim | Classes | Embedding source | Reason |
|---|---|---|---|---|---|
| **Fashion-MNIST features** | 70k | 512 | 10 | CLIP ViT-B/32 image encoder | Smallest sanity check; everyone knows it |
| **CIFAR-100** | 60k | 512 | 100 | CLIP ViT-B/32 image encoder | Many classes, balanced, hard but tractable |
| **ImageNet-1k features** | 1.28M | 768 | 1000 | DINOv2 ViT-B/14 or CLIP ViT-L/14 | The big one. Real-world hard. Many classes. |
| **20 Newsgroups** | 18.8k | 384 | 20 | `sentence-transformers/all-MiniLM-L6-v2` | Text-domain coverage |
| **AG News** | 127k | 384 | 4 | `sentence-transformers/all-MiniLM-L6-v2` | Larger text dataset, fewer classes |
| **DBpedia-14** | 630k | 384 | 14 | `sentence-transformers/all-MiniLM-L6-v2` | Largest pure-text labeled embedding corpus |

Optional but recommended:

- **GloVe-840B with WordNet supersense labels** for word-level clustering
- **MS MARCO passages** with topic clusters (semi-supervised)
- **iNaturalist embeddings** if available — many fine-grained classes

### 4.2 Pipeline for each dataset

Add a `scripts/build_labeled_dataset.py` that:

1. Downloads raw data with deterministic checksum verification.
2. Embeds with a pinned model (record exact HF revision hash).
3. Writes `vectors.parquet` (float32) and `labels.parquet` (int64) with a `manifest.json` containing model, revision, embedding date, row count, dim, class count.
4. Caches under `~/.cache/clostera/datasets/<name>/<revision>/`.

### 4.3 Methods compared on each dataset

- `faiss.Kmeans` (plain k-means in float space) — quality reference
- `faiss` PQ-space clustering (PQ → k-means on codes) — direct competitor
- `faiss` OPQ + PQ-space clustering — direct competitor
- `clostera-fastest`
- `clostera-quality`
- `sklearn.MiniBatchKMeans` (only at ≤ 1M dataset size; sanity check)
- `pqkmeans` original (legacy reference)

### 4.4 Metrics

For each `(dataset, method, K)` cell:

- Purity, ARI, NMI, V-measure (homogeneity, completeness)
- Reconstruction MSE on holdout
- Encoder train time, encode time, cluster time, peak RSS
- Median of 3 runs, std

Set `K` to the true class count for primary tables. Report a small sweep around it (`0.5x`, `1x`, `2x`, `4x` true K) in supplementary tables to show robustness.

### 4.5 Auto-K honesty test

The current 20/20 perfect auto-K result on synthetic data is suspicious. Re-run the auto-K methods (`centroid_silhouette`, `davies_bouldin`, `elbow`, `bic`) on the **labeled real datasets** above. Real auto-K accuracy on ImageNet-1k or DBpedia-14 will not be 20/20. That's fine. Report what it actually is. Honesty here buys more trust than synthetic perfection.

---

## 5. Benchmark Track 3 — The Billion-Vector Demonstration

The tagline says "billion scale." The repo currently runs 10M. Close that gap.

### 5.1 Required datasets at 1B scale

Pick at least one. Two is better. All three is the gold standard.

- **SIFT1B (BIGANN)** — 128-dim, 1B vectors, ~120 GB on disk. The canonical billion-vector dataset. http://corpus-texmex.irisa.fr/
- **Deep1B** — 96-dim, 1B vectors, image embeddings. https://research.yandex.com/datasets/biganns
- **Yandex T2I-1B** — 200-dim, 1B vectors, text-to-image embeddings. https://research.yandex.com/datasets/biganns
- **Microsoft SPACEV-1B** — 100-dim, 1B vectors. https://github.com/microsoft/SPTAG/tree/main/datasets/SPACEV1B

These have no class labels (they're ANN benchmarks), so quality reduces to **reconstruction MSE** and **inertia**. That's fine — at this scale, *can it run at all on one machine* is the headline, and reconstruction quality is the right secondary metric.

### 5.2 What to report at 1B

- End-to-end wall-clock (encode train + encode + cluster)
- Peak RSS
- Disk I/O (parquet streaming case)
- Reconstruction MSE on a 1M holdout
- The hardware block from §3.5
- Direct FAISS comparison at the same scale, same hardware, same parameters

### 5.3 If the hardware doesn't permit 1B

Be explicit. Run the largest scale that fits, say so plainly:

> "Largest committed run: 250M × 128 (SIFT) on a 24-core / 256 GB machine. The 1B claim is supported by linear extrapolation from N-sweep up to 250M; a full 1B run requires hardware not currently available to the project. PRs welcome."

That sentence is worth more than another moth metaphor.

### 5.4 Reproduction script

A single command should reproduce each scale:

```bash
python scripts/run_billion_benchmark.py \
  --dataset sift1b \
  --download-dir /data/sift1b \
  --output-json benchmarks/results/sift1b.json \
  --backends faiss,clostera-fastest,clostera-quality \
  --hardware-profile machine.yaml
```

---

## 6. Methodology Rules (Apply to All Tracks)

Non-optional. The agent should refuse to commit a benchmark that violates these.

1. **One seed per run, all libraries get the same seed.**
2. **One thread budget per run, all libraries get the same budget.** Set every relevant env var. Document the value.
3. **Pin CPU governor to `performance` on Linux.** Disable Turbo Boost or document it on. Same setting for all libraries in a run.
4. **Discard a warm-up run.** Report the median of ≥ 3 timed runs.
5. **Memory measurement is peak RSS, not heap, not anything else.** Use `psutil` at 100 ms cadence or `/usr/bin/time -v`.
6. **Same input bytes for all libraries in a run.** Load once, hand the same array/parquet to each.
7. **Log the exact library versions** to JSON: `faiss-cpu==X.Y.Z`, `clostera==X.Y.Z`, `numpy==X.Y.Z`, `pyarrow==X.Y.Z`, plus FAISS BLAS backend (`faiss.get_compile_options()`).
8. **Don't drop unflattering rows.** If FAISS wins on a metric, the table shows FAISS winning on that metric. The README explains when and why.
9. **Confidence intervals or standard deviations on every speed claim.** Single-point timings are not allowed in the README.
10. **No `nredo > 1` for FAISS unless clostera also gets equivalent restarts.** Match restart counts exactly.

---

## 7. Repository Changes Required

### 7.1 New files

```
scripts/
  benchmark_faiss_head_to_head.py   # Track 1 driver
  build_labeled_dataset.py          # Track 2 dataset builder
  benchmark_labeled_quality.py      # Track 2 driver
  run_billion_benchmark.py          # Track 3 driver
  collect_hardware_profile.py       # emits machine.yaml
docs/
  scope.md                          # full scope writeup (§2)
  benchmarks.md                     # methodology (§6) in detail
  reproducing.md                    # one section per benchmark
benchmarks/results/
  faiss-head-to-head-1m.json
  faiss-head-to-head-10m.json
  faiss-head-to-head-100m.json
  faiss-head-to-head-1b.json
  labeled-quality.json
  sift1b.json
  deep1b.json   # if run
machine.yaml                        # current hardware profile, gitignored example provided
```

### 7.2 Dependencies to add

`pyproject.toml` `[project.optional-dependencies]`:

```toml
benchmarks = [
  "faiss-cpu>=1.8",
  "scikit-learn>=1.4",
  "sentence-transformers>=3.0",   # for text embedding pipelines
  "open_clip_torch>=2.24",        # for image embeddings
  "datasets>=2.20",               # HuggingFace dataset loaders
  "pqkmeans",                     # legacy reference, optional
  "psutil>=5.9",
  "pyarrow>=15",
]
```

### 7.3 CI

Add `.github/workflows/benchmark-smoke.yml`: runs the 1M-scale FAISS head-to-head and the smallest labeled dataset (Fashion-MNIST) on every push. Fail the build if clostera regresses by > 10% on speed or > 5% on quality vs. last green commit. Full benchmarks remain manual.

---

## 8. README Rewrite Guidelines

The README is currently writing checks the benchmarks don't cash. Fix that. The goal isn't to become dry — it's to make every line of swagger load-bearing.

### 8.1 What to keep

- A confident, opinionated voice. This isn't `numpy`'s README. Some personality is allowed.
- The historical framing: *the original `pqkmeans` proved an idea, this is its modern implementation.* That's a real story.
- Architecture details that matter to users: Rust core, NEON kernels, parquet streaming, explicit metric selection, automatic algorithm selection, deterministic seeds.
- The `Clusterer` zero-tuning quick start. It's good API design and should be the first code block.
- The full parameter reference. It's thorough and useful.

### 8.2 What to cut

These are the worst offenders. Delete or replace each:

- "**The Billion-Vector Resurrection**" → just "**clostera**" with a one-line tagline.
- "**They told you that clustering massive high-dimensional vector collections on a single machine was a fool's errand. They said you needed a cluster, a distributed headache, and a cloud bill large enough to ruin your week. They were wrong.**" → cut entirely. Replace with one sentence stating what the library does.
- "**The Miracle of 30.8x: Bending Time**" → "**Performance**". Numbers in tables, not in headings.
- "**The Alchemy of Memory: Zero-RAM Scaling**" → "**Out-of-core workflows**".
- "**The Oracle of K**" → remove until auto-K has current benchmark coverage.
- "**The Obsidian Core**" → "**Architecture**".
- "**The Benchmarks of Truth**" → "**Benchmarks**".
- "**Welcome to the 🦋 Clostera era.**" → cut.
- The moth/spindle etymology can stay, but trim from ~200 words to ~60 and move below the fold.
- The BaseModel.AI / Synerise / Cleora cross-promo in the lede → move to a single-line "Origins" footer at the bottom.
- Every 🦋 emoji in section bodies. One in the project name is plenty.

### 8.3 What to add (above the fold)

```
clostera
========
Single-machine billion-scale vector clustering. CPU only, GPU optional never.

[Headline benchmark badge: FAISS vs clostera, latest 1B run, this hardware, this date]

pip install clostera
```

Then, in this order:

1. **A 5-line "what / when / why" block.** What it is, when to use it (vs. FAISS), why it exists.
2. **Quick start** — `Clusterer(k=..., metric=..., algorithm="auto")`.
3. **Headline benchmark table** — clostera vs FAISS at 10M and 1B, on a real dataset. Hardware block linked underneath. **No table without a hardware block.**
4. **When to use clostera vs FAISS** — a small decision matrix. Honesty here is a competitive advantage.
5. **Features** — bullet list, not three paragraphs of metaphor.
6. **Architecture** — keep the existing technical content, lose the section title flourish.
7. **Quality benchmarks** — Track 2 results, with FAISS in every table.
8. **Scale benchmarks** — Track 1 + Track 3 results.
9. **Algorithm auto-mode** — honest selector results across `N`, `D`, `K`, and metric.
10. **API reference** — keep as-is, it's solid.
11. **Reproducing benchmarks** — one block per benchmark.
12. **Limitations** — new section. See §8.5.
13. **Origins / acknowledgements** — moth, spindle, `pqkmeans`, Synerise. ~5 lines.

### 8.4 The "When clostera vs FAISS" matrix

Put this near the top. It's the single most credibility-restoring addition you can make.

| If you need... | Use |
|---|---|
| Plain float k-means at any scale | **FAISS** (`faiss.Kmeans`) |
| PQ-space clustering with parquet streaming and RAM bounds | **clostera** |
| OPQ-space clustering with first-class Apple Silicon support | **clostera** |
| Cluster + index together for ANN search | **FAISS** (`IndexIVFPQ`) |
| The lowest possible reconstruction MSE at given M, Ks | Whichever wins on your data — see Track 2 tables |
| GPU acceleration | **FAISS-GPU** or **RAPIDS cuVS** |
| Distributed across many machines | Spark MLlib, Dask-ML — not this |

If clostera doesn't actually win any of these matchups in the benchmarks, the README must say so and the project's purpose must be restated honestly. That outcome is unlikely given the engineering invested, but the rule stands.

### 8.5 The Limitations section (new, mandatory)

Required content:

- "clostera does not currently support [list]."
- "FAISS is faster than clostera at [specific configurations]."
- "clostera trades [X] for [Y] in default mode."
- "Auto-K accuracy on real labeled datasets is [actual number], not 100%."
- "Maximum tested scale on this hardware: [actual number]."

A real Limitations section is the cheapest credibility you'll ever buy.

### 8.6 Allowed bombast budget

You're permitted, total, across the README:

- **One** opinionated tagline ("Single-machine billion-scale vector clustering. CPU only, GPU optional never." or similar).
- **One** identity flourish (the moth/spindle paragraph, trimmed).
- **Up to three** confident comparative claims, each immediately backed by a table.
- **Zero** epic-fantasy section titles ("The Alchemy of...", "The Oracle of...", "Welcome to the X era").
- **Zero** "they said it couldn't be done" framing.
- **One** emoji in the project name. None in section bodies.
- **Zero** uses of "miracle", "alchemy", "oracle", "obsidian", "resurrection", "bending time", "the era of".

Bombast lands when it's rare and earned. Right now it's wallpaper.

### 8.7 Voice examples

**Don't:**
> *They told you that clustering massive high-dimensional vector collections on a single machine was a fool's errand. They were wrong. Welcome to the 🦋 Clostera era.*

**Do:**
> clostera clusters a billion 128-dim vectors on a 24-core box in under [N] minutes, beats FAISS by [X]% on PQ-space clustering throughput on the same hardware, and matches FAISS within [Y]% on reconstruction MSE. The benchmarks are below. The code reproduces them with one command.

The second version is more confident, not less, because it cashes its claims.

---

## 9. Acceptance Criteria

The agent should consider this work done when, and only when, all of the following are true:

**Benchmarks**

- [ ] FAISS appears in every benchmark table in the README. No table without FAISS.
- [ ] At least 4 scales: 1M, 10M, 100M, 1B. The 1B row exists and is reproducible.
- [ ] At least 3 labeled real-world embedding datasets benchmarked end-to-end with quality metrics.
- [ ] All speed numbers are medians of ≥ 3 runs with reported std.
- [ ] Every benchmark JSON contains the §3.5 hardware block.
- [ ] Auto-K is re-evaluated on real labeled datasets and the numbers — whatever they are — are in the README.

**README**

- [ ] No section title from the §8.2 banned list survives.
- [ ] The "When clostera vs FAISS" matrix is above the fold.
- [ ] A Limitations section exists and is honest.
- [ ] The BaseModel.AI / Synerise / Cleora content is in a single bottom-of-readme footer, not the lede.
- [ ] Every superlative is within ~2 lines of a table that justifies it.
- [ ] The first code example a reader sees still works in under 10 seconds on a laptop.

**Repository**

- [ ] `scripts/run_billion_benchmark.py` exists and runs.
- [ ] `docs/scope.md` exists and contains the full §2 content.
- [ ] CI runs the smoke benchmark on every push.
- [ ] `pyproject.toml` lists `faiss-cpu` under `[benchmarks]` extras.

**Vibes**

- [ ] A skeptical reader who's done this work before reads the README, scrolls to the benchmarks, and says *"huh, fair enough"* instead of closing the tab.

---

## 10. Order of Operations

Suggested execution sequence for the agent:

1. Set up `faiss-cpu` and write the FAISS adapter in `scripts/benchmark_faiss_head_to_head.py`. Get a 1M run working end-to-end first.
2. Run Track 1 at 1M and 10M. Commit results. Update README's headline table.
3. Build the labeled-dataset pipeline. Get Fashion-MNIST + CLIP working first as a smoke test.
4. Run Track 2 across all three required datasets. Commit results.
5. Re-run auto-K on labeled datasets. Update the auto-K section honestly.
6. Run Track 1 at 100M. Identify any scaling issues.
7. Run Track 3 at the largest scale the available hardware supports. If under 1B, document the gap explicitly per §5.3.
8. Rewrite the README per §8. Cut first, add second.
9. Add the Limitations section. Be specific.
10. Wire up the smoke CI.
11. Tag a release. Write release notes that mention exactly what changed and why ("benchmarks now include FAISS"). That release notes line, by itself, fixes 80% of the credibility problem.

Do not skip step 1. Without FAISS in the tables, every other step is decoration.

---

*Stay confident. Stay specific. Let the numbers do the bragging.*

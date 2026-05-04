# AutoExactV1 Dense Exact Selector

Date: 2026-04-29

This note preserves the current no-peeking static selector for choosing among
the dense exact Clostera modes:

- `dense-exact-random`
- `dense-exact-row`
- `dense-exact-nredo`

The selector uses only `K`, `N`, dimensionality, and metric. It does not inspect
the dataset distribution, labels, objective values, or calibration samples.

## Selector

```python
def select_dense_exact_mode(K: int, N: int, D: int, metric: str) -> str:
    kd = K / D
    cosine = metric == "cosine"

    # Initialization risk dominates here; nredo is worth the extra work.
    if K <= 8 and D >= 384:
        return "dense-exact-nredo"

    # Million-scale cosine ANN cases benefited from extra restarts at low K.
    if cosine and N >= 1_000_000 and K <= 64:
        return "dense-exact-nredo"

    # High-K or high K/D favors the rowwise fused path.
    if K >= 256:
        return "dense-exact-row"

    if kd >= 0.5:
        return "dense-exact-row"

    # Empirically good high-D middle band: text/image embeddings around K 28-64.
    if D >= 384 and 0.07 <= kd <= 0.18:
        return "dense-exact-row"

    # Default: fastest/stable enough for most ordinary cases.
    return "dense-exact-random"
```

## Validation Snapshot

Validated against the completed real-world and ANN sweep:

`/data/jack.dabrowski/clostera/results/grand-pareto-resweep-20260426-postfaiss.json`

Same-`K` comparisons only.

| Metric | Result |
| --- | ---: |
| Cells evaluated | 76 |
| Picks: `dense-exact-row` | 34 |
| Picks: `dense-exact-random` | 26 |
| Picks: `dense-exact-nredo` | 16 |
| Exact match vs 3-method oracle | 43 / 76 |
| Average quality loss vs 3-method oracle | 0.235% |
| Worst quality loss vs 3-method oracle | 2.328% |
| Rows with >2% quality loss vs 3-method oracle | 1 / 76 |

Against same-`K` FAISS:

| Metric | Result |
| --- | ---: |
| Faster than FAISS fastest | 76 / 76 |
| Faster than FAISS quality-best | 76 / 76 |
| Strictly better quality than FAISS quality-best | 44 / 76 |
| Within 2% quality of FAISS quality-best | 76 / 76 |
| Chosen over FAISS by 2%-or-2x rule | 76 / 76 |
| Min speedup over FAISS fastest | 4.82x |
| Median speedup over FAISS fastest | 15.11x |
| Max speedup over FAISS fastest | 54.57x |

## Interpretation

This is good enough to ship as a first static auto policy for the dense exact
family. It is not a perfect oracle, but it preserves almost all observed quality
while keeping the same-`K` FAISS comparison decisively favorable on the completed
real-world and ANN sweep.

## Synthetic Checkpoint

Current huge-synthetic sweep snapshot:

`/data/jack.dabrowski/clostera/results/synthetic-large-scale-pareto-20260427.json`

On `n100m_k2048_d1024_iso_gaussian_balanced`, `N=100,000,000`,
`D=1024`, true `K=2048`, the selector predicts `dense-exact-row` for the
tested `K` values because `K >= 256`. So far that matches the observed dense
winner and the global completed-row winner.

| Metric | K | Global speed/V winner | Time | V-measure |
| --- | ---: | --- | ---: | ---: |
| L2 | 512 | `dense-exact-row` | 185.525s | 0.086454 |
| L2 | 1024 | `dense-exact-row` | 245.564s | 0.213472 |
| L2 | 2048 | `dense-exact-row` | 391.388s | 0.519382 |
| L2 | 4096 | `dense-exact-row` | 727.583s | 0.877278 |
| cosine | 512 | `dense-exact-row` | 383.197s | 0.097825 |
| cosine | 1024 | `dense-exact-row` | 436.892s | 0.322263 |
| cosine | 2048 | `dense-exact-row` | 585.337s | 0.637041 |
| cosine | 4096 | `dense-exact-row` | 916.958s | 0.983364 |

The compressed paths are not competitive on this dataset so far. For example,
at true `K=2048`, `fastest+pq4-fastscan` has much lower V-measure:

| Metric | `dense-exact-row` time / V | `fastest+pq4-fastscan` time / V |
| --- | ---: | ---: |
| L2 | 391.388s / 0.519382 | 607.466s / 0.018932 |
| cosine | 585.337s / 0.637041 | 872.775s / 0.018898 |

FAISS has not produced a competitive completed row on this dataset. Most FAISS
rows timed out or were pruned after timeout; the only completed FAISS row in
this snapshot is L2 `faiss-kmeans` at `K=512`, which took 1786.073s with
V-measure 0.079869.

The second synthetic dataset, `n100m_k256_d1024_mixed_curse`, is still partial.
Only early L2 exact/random/faisslike rows have completed at this checkpoint, so
it is not enough to validate the selector's `row` choices at `K >= 128` yet.

For huge synthetic and billion-scale runs, treat this as the dense-exact
sub-selector only. The global auto policy still needs to choose between dense
exact, sampled dense exact, PQ4/FastScan, PQ8/ADC, hybrid refinement, and future
large-scale paths.

## Pareto Heuristic Selector Checkpoint

Date: 2026-05-04

This section evaluates a broader selector against the multi-emitted Pareto
heuristic table:

`benchmarks/results/heuristic_winner_table_multi_20260504.csv`

The table emits every variant that is within 3% of the best quality score and
at least 1.5x faster than the best-quality variant. If no variant qualifies, it
emits the best-quality variant. A selector is counted as correct when its pick
appears in that emitted set for the given `(dataset, metric, K)`.

Quality metrics differ by dataset family:

- labeled real datasets: V-measure, higher is better
- real ANN L2: cluster MSE, lower is better
- real ANN cosine: assigned-center cosine similarity, higher is better
- synthetic L2: full cluster MSE, lower is better
- synthetic cosine: full cosine loss, lower is better

The current unfinished synthetic dataset was excluded from this checkpoint.

### Recommended 3-Variant Rule

```python
def select_pareto_auto_mode(N: int, D: int, K: int, metric: str) -> str:
    # Low-dimensional ANN-like high-K workloads favored hybrid refinement.
    if D <= 128 and K >= 256:
        return "quality+hybrid-L16"

    # Middle-K region usually benefited from randomized dense initialization.
    if 32 < K <= 200:
        return "clostera-dense-exact-random"

    # Default and large-K path: fused rowwise dense exact.
    return "clostera-dense-exact-row"
```

The rule intentionally ignores `metric` and `N` for now. Searches with `N` and
metric splits improved fit only slightly and mostly introduced dataset-shaped
thresholds. The simpler rule is easier to explain and should generalize better.

| Split | Correct | Total | Accuracy |
| --- | ---: | ---: | ---: |
| Overall | 104 | 130 | 80.0% |
| Real | 74 | 90 | 82.2% |
| Synthetic | 30 | 40 | 75.0% |
| Cosine | 50 | 65 | 76.9% |
| L2 | 54 | 65 | 83.1% |

Dataset-level accuracy:

| Dataset | Correct | Total | Accuracy |
| --- | ---: | ---: | ---: |
| `20newsgroups` | 12 | 12 | 100.0% |
| `ag-news` | 10 | 12 | 83.3% |
| `cifar100` | 9 | 12 | 75.0% |
| `dbpedia-14` | 6 | 12 | 50.0% |
| `fashion-mnist` | 8 | 12 | 66.7% |
| `gist-960-euclidean` | 10 | 10 | 100.0% |
| `glove-100-angular` | 9 | 10 | 90.0% |
| `sift-128-euclidean` | 10 | 10 | 100.0% |
| `n100m_k2048_d1024_iso_gaussian_balanced` | 8 | 8 | 100.0% |
| `n100m_k256_d1024_mixed_curse` | 6 | 8 | 75.0% |
| `n100m_k256_d512_iso_gaussian_zipf` | 6 | 8 | 75.0% |
| `n100m_k64_d256_swiss_roll_lifted` | 2 | 8 | 25.0% |
| `n1b_k1024_d256_hub_inducing` | 8 | 8 | 100.0% |

### Tradeoffs Tested

- Always choosing `clostera-dense-exact-row` hits 88 / 130 rows (67.7%).
- A two-variant `{row, random}` rule can reach 96 / 130 (73.8%) with a simple
  `K` threshold.
- The recommended three-variant rule reaches 104 / 130 (80.0%) while keeping
  the output set to `{row, random, quality+hybrid-L16}`.
- A slightly more fitted three-variant tree reaches 106 / 130 (81.5%), but it
  uses thresholds like `N <= 200k` and `K <= 14`; this looks less stable.
- A four-variant rule adding `clostera-dense-exact-nredo` can reach 111 / 130
  (85.4%), but that extra variant is mostly justified by a few low-dimensional
  synthetic rows and should wait for more synthetic coverage.

Current recommendation: use the three-variant rule above as the first global
Pareto selector skeleton, then add `nredo` only if the completed 1B and 250M/500M
synthetic rows continue to show a stable low-dimensional/mid-K pattern.

### Quality-Guarded V2 Rule

The simple three-variant rule is too coarse when quality loss must be capped.
Its worst bounded quality miss is 52.3% on the large low-dimensional synthetic
swiss-roll case. The following extended rule keeps the simple rule as the
backbone but adds quality guardrails for observed high-regret regions:

```python
def select_pareto_auto_mode_v2(N: int, D: int, K: int, metric: str) -> str:
    # Large, low-dimensional, mid-K data showed severe dense-random misses.
    if N >= 10_000_000 and D <= 256:
        if metric == "sqeuclidean" and 32 <= K <= 64:
            return "quality+adc+nredo"
        if metric == "cosine" and K == 64:
            return "clostera-default"
        if 32 <= K <= 128:
            return "clostera-dense-exact-nredo"

    # Very small L2 K can favor coreset quality over dense exact speed.
    if metric == "sqeuclidean" and K <= 2:
        return "quality+adc+coreset"

    # Low-K initialization risk.
    if K <= 8:
        return "clostera-dense-exact-nredo"

    # Small high-dimensional image embeddings had a stable K=10 fastest win.
    if N <= 100_000 and D >= 512 and K == 10:
        return "clostera-fastest"

    # Medium-size 384D text cosine at very low K benefited from hybrid PQ4 LUT.
    if 500_000 <= N <= 1_000_000 and D == 384 and metric == "cosine" and K <= 16:
        return "quality+hybrid-L4+pq4-fastscan-lut-cluster"

    # Same text band, L2 K=14 favored random dense exact.
    if 500_000 <= N <= 1_000_000 and D == 384 and metric == "sqeuclidean" and K == 14:
        return "clostera-dense-exact-random"

    # Low-dimensional ANN-like high-K workloads favored hybrid refinement.
    if D <= 128 and K >= 256:
        return "quality+hybrid-L16"

    # Middle-K region usually benefited from randomized dense initialization.
    if 32 < K <= 200:
        return "clostera-dense-exact-random"

    # Default and large-K path: fused rowwise dense exact.
    return "clostera-dense-exact-row"
```

Validation against the same multi-emitted Pareto table:

| Rule | Correct | Total | Accuracy | Max bounded quality loss on misses | Misses above 5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Simple 3-variant rule | 104 | 130 | 80.0% | 52.35% | 10 |
| Quality-guarded V2 | 118 | 130 | 90.8% | 3.81% | 0 |

V2 miss summary:

| Metric | Value |
| --- | ---: |
| Misses | 12 / 130 |
| Median bounded quality loss on misses | 0.117% |
| Mean bounded quality loss on misses | 0.848% |
| Max bounded quality loss on misses | 3.814% |
| Median time delta on misses | -9.18% |
| Mean time delta on misses | -10.85% |
| Worst slowdown on misses | +45.1% |

Prediction counts:

| Variant | Count |
| --- | ---: |
| `clostera-dense-exact-row` | 58 |
| `clostera-dense-exact-random` | 45 |
| `clostera-dense-exact-nredo` | 12 |
| `quality+hybrid-L16` | 8 |
| `quality+adc+nredo` | 2 |
| `clostera-fastest` | 2 |
| `quality+adc+coreset` | 1 |
| `quality+hybrid-L4+pq4-fastscan-lut-cluster` | 1 |
| `clostera-default` | 1 |

The extra branches are less elegant than the three-variant rule, but they are
targeted guardrails rather than user-facing knobs. The remaining miss table is
stored at:

`benchmarks/results/quality_guard_v2_conservative_misses_vs_heuristic_20260504.csv`

## Production Integration

Implemented on 2026-05-04 as the high-level
`Clusterer(k=..., metric=..., algorithm="auto")` rule. `K` and metric are
required. The high-level boolean `fastest` mode, high-level
`quality_mode` selector, and auto-K path were removed from the production API;
users either keep `algorithm="auto"` or pass a concrete algorithm name with an
explicit `K` and metric.

The implementation adds one production safety guard before the benchmark rule:
in-memory tiny datasets with `N <= 4096` use dense exact directly, because PQ
codebook training can be ill-posed when the dataset is smaller than the default
codebook size. After that guard, the V2 rule above maps to these concrete
backends:

- `clostera-dense-exact-row`: `DenseKMeans(init="kmeans++", nredo=1)` with the
  rowwise assignment kernel selected during fit/predict.
- `clostera-dense-exact-random`: `DenseKMeans(init="random", nredo=1)`.
- `clostera-dense-exact-nredo`: `DenseKMeans(init="kmeans++", nredo=3)`.
- `clostera-fastest`: non-OPQ compressed `PQKMeans`.
- `quality+adc+nredo`: OPQ ADC with `nredo=4`.
- `quality+adc+coreset`: OPQ ADC with lightweight coreset training samples.
- `quality+hybrid-L16`: OPQ hybrid exact refinement with `top_l=16`.
- `quality+hybrid-L4+pq4-fastscan-lut-cluster`: OPQ PQ4 hybrid `top_l=4` with
  the PQ4 FastScan and cluster-calibrated LUT runtime path selected during
  fit/predict.
- `clostera-default`: the previous OPQ auto path.

Path-like inputs cannot currently use dense exact or hybrid exact refinement,
because those paths require raw vectors in memory. If the rule selects one of
those modes for a path-like input, production falls back to `clostera-default`.

Revisit the rare guardrail branches after the remaining 250M/500M/1B synthetic
datasets finish; branches with only one supporting row should either be
validated or collapsed back into the simpler backbone.

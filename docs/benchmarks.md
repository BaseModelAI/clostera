# Benchmark Methodology

The benchmark protocol in this repository follows the hardening rules captured in `HARDENING.md`.

## Common rules

1. One seed per run. Every library gets the same seed.
2. One thread budget per run. `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `BLIS_NUM_THREADS`, and `RAYON_NUM_THREADS` are set to the same value.
3. Linux runs pin the CPU governor to `performance`. Turbo/boost state is captured in the hardware block.
4. A warm-up run is discarded. Reported numbers are medians of at least three timed runs.
5. Memory is peak RSS sampled at 100 ms cadence.
6. Every library sees the same input bytes for a given run.
7. JSON outputs log exact package versions and FAISS compile options.
8. Unflattering rows are not dropped.
9. README speed claims are backed by medians and standard deviations.
10. FAISS restart counts remain matched to clostera restart behavior.

## Metrics

Every benchmark row reports, when applicable:

- encoder/PQ fit time
- encode time and throughput
- cluster time
- end-to-end time
- peak RSS
- reconstruction MSE on a deterministic holdout
- inertia / WCSS on the holdout
- final cluster count
- Purity / ARI / NMI / V-measure / homogeneity / completeness on labeled datasets

## Tracks

- `scripts/benchmark_faiss_head_to_head.py`: FAISS vs clostera on the scale ladder.
- `scripts/build_labeled_dataset.py`: deterministic labeled embedding corpora builder.
- `scripts/benchmark_labeled_quality.py`: real-world clustering quality suite.
- `scripts/run_billion_benchmark.py`: billion-scale reproduction entrypoint.
- `scripts/collect_hardware_profile.py`: captures `machine.yaml`.

#!/usr/bin/env bash
set -euo pipefail
cd '/benchmark/clostera/repo'
mkdir -p '/benchmark/clostera/results' '/benchmark/clostera/logs' '/benchmark/clostera/tmp/gist-unlocked-exact-20260427'
if [ -f '/benchmark/clostera/venv/bin/activate' ]; then
  source '/benchmark/clostera/venv/bin/activate'
fi
if [ -f "$HOME/.cargo/env" ]; then
  source "$HOME/.cargo/env"
fi
export RAYON_NUM_THREADS=64
export OPENBLAS_NUM_THREADS=64
export GOTO_NUM_THREADS=64
export OMP_NUM_THREADS=64
export OMP_THREAD_LIMIT=64
export OMP_DYNAMIC=FALSE
export MKL_NUM_THREADS=64
export MKL_DYNAMIC=FALSE
export BLIS_NUM_THREADS=64
export NUMEXPR_NUM_THREADS=64
export VECLIB_MAXIMUM_THREADS=64
export OMP_PROC_BIND=spread
export OMP_PLACES=cores
export CLOSTERA_SIMD='auto'
export CLOSTERA_CPU_AFFINITY='0-63'
echo "started gist-unlocked-exact-20260427 $(date --iso-8601=seconds) on $(hostname)" > '/benchmark/clostera/logs/gist-unlocked-exact-20260427.log'
set +e
'taskset' '-c' '0-63' 'python' 'scripts/benchmark_grand_clustering_sweep_cached.py' '--ann-dataset-path' '/benchmark/clostera/datasets/ann/gist-960-euclidean.hdf5' '--output-json' '/benchmark/clostera/results/gist-unlocked-exact-20260427.json' '--hardware-profile' '/benchmark/clostera/results/gist-unlocked-exact-20260427.hardware.json' '--scratch-dir' '/benchmark/clostera/tmp/gist-unlocked-exact-20260427' '--threads' '64' '--sample-rows' '32768' '--train-rows' '16384' '--auto-k-sample-rows' '32768' '--batch-rows' '262144' '--pq-iterations' '8' '--cluster-iterations' '20' '--opq-iterations' '3' '--run-timeout-seconds' '600' '--warmup-runs' '0' '--timed-runs' '1' '--metrics' 'sqeuclidean,cosine' '--simd-mode' 'auto' '--ann-k-grid' '128,256,512' '--max-ann-exact-k' '512' '--max-large-exact-k' '512' '--large-exact-row-threshold' '500000' '--large-exact-dim-threshold' '512' '--variants' 'clostera-dense-exact,clostera-dense-exact-random,clostera-dense-exact-faisslike,clostera-dense-exact-sharded,clostera-dense-exact-row,clostera-dense-exact-blas,clostera-dense-exact-nredo,clostera-dense-exact-bound,quality+hybrid-exact,quality+hybrid-exact+flash,quality+hybrid-exact+pdx,quality+hybrid-exact+pdx-prune' '--faiss-methods' 'faiss-kmeans' '--auto-codecs' '' >> '/benchmark/clostera/logs/gist-unlocked-exact-20260427.log' 2>&1
rc=$?
set -e
echo "$rc" > '/benchmark/clostera/logs/gist-unlocked-exact-20260427.status'
echo "finished gist-unlocked-exact-20260427 rc=$rc $(date --iso-8601=seconds)" >> '/benchmark/clostera/logs/gist-unlocked-exact-20260427.log'
exit "$rc"

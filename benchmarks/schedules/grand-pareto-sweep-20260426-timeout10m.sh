#!/usr/bin/env bash
set -euo pipefail
cd '/data/jack.dabrowski/clostera/repo'
mkdir -p '/data/jack.dabrowski/clostera/results' '/data/jack.dabrowski/clostera/logs' '/data/jack.dabrowski/clostera/tmp/grand-pareto-sweep-20260426-timeout10m'
if [ -f '/data/jack.dabrowski/clostera/venv/bin/activate' ]; then
  source '/data/jack.dabrowski/clostera/venv/bin/activate'
fi
if [ -f "$HOME/.cargo/env" ]; then
  source "$HOME/.cargo/env"
fi
export RAYON_NUM_THREADS=128
export OPENBLAS_NUM_THREADS=128
export OMP_NUM_THREADS=128
export MKL_NUM_THREADS=128
export BLIS_NUM_THREADS=128
export OMP_PROC_BIND=spread
export OMP_PLACES=cores
export CLOSTERA_SIMD='auto'
echo "started grand-pareto-sweep-20260426-timeout10m $(date --iso-8601=seconds) on $(hostname)" > '/data/jack.dabrowski/clostera/logs/grand-pareto-sweep-20260426-timeout10m.log'
set +e
'taskset' '-c' '0-127' 'python' 'scripts/benchmark_grand_clustering_sweep_cached.py' '--labeled-dataset-dir' '/data/jack.dabrowski/clostera/datasets/labeled/fashion-mnist' '--labeled-dataset-dir' '/data/jack.dabrowski/clostera/datasets/labeled/20newsgroups' '--labeled-dataset-dir' '/data/jack.dabrowski/clostera/datasets/labeled/ag-news' '--labeled-dataset-dir' '/data/jack.dabrowski/clostera/datasets/labeled/dbpedia-14' '--labeled-dataset-dir' '/data/jack.dabrowski/clostera/datasets/labeled/cifar100' '--ann-dataset-path' '/data/jack.dabrowski/clostera/datasets/ann/sift-128-euclidean.hdf5' '--ann-dataset-path' '/data/jack.dabrowski/clostera/datasets/ann/glove-100-angular.hdf5' '--ann-dataset-path' '/data/jack.dabrowski/clostera/datasets/ann/gist-960-euclidean.hdf5' '--output-json' '/data/jack.dabrowski/clostera/results/grand-pareto-sweep-20260426-timeout10m.json' '--hardware-profile' '/data/jack.dabrowski/clostera/results/grand-pareto-sweep-20260426-timeout10m.hardware.json' '--scratch-dir' '/data/jack.dabrowski/clostera/tmp/grand-pareto-sweep-20260426-timeout10m' '--threads' '128' '--sample-rows' '32768' '--train-rows' '16384' '--auto-k-sample-rows' '32768' '--batch-rows' '262144' '--pq-iterations' '8' '--cluster-iterations' '20' '--opq-iterations' '3' '--run-timeout-seconds' '600' '--warmup-runs' '0' '--timed-runs' '1' '--metrics' 'sqeuclidean,cosine' '--simd-mode' 'auto' '--ann-k-grid' '64,128,256,512' '--max-ann-exact-k' '128' '--max-large-exact-k' '64' '--large-exact-row-threshold' '500000' '--large-exact-dim-threshold' '512' '--k-multipliers' '0.5' '1.0' '2.0' '4.0' '--variants' 'clostera-dense-exact,clostera-dense-exact-bound,clostera-fastest,fastest+pq4-fastscan,quality+adc,quality+adc+nredo,quality+adc+coreset,quality+adc+pq4-fastscan,quality+adc+pq4-fastscan-lut-cluster,quality+hybrid-L4,quality+hybrid-L8,quality+hybrid-L16,quality+hybrid-L4+pq4-fastscan,quality+hybrid-L4+pq4-fastscan-lut-cluster,quality+hybrid-exact,quality+hybrid-exact+flash,quality+hybrid-exact+pdx,quality+hybrid-exact+pdx-prune' '--faiss-methods' 'faiss-kmeans,faiss-pq8,faiss-opq-pq8,faiss-pq4,faiss-opq-pq4' '--auto-codecs' 'clostera-auto-pq8,clostera-auto-pq4-fastscan' >> '/data/jack.dabrowski/clostera/logs/grand-pareto-sweep-20260426-timeout10m.log' 2>&1
rc=$?
set -e
echo "$rc" > '/data/jack.dabrowski/clostera/logs/grand-pareto-sweep-20260426-timeout10m.status'
echo "finished grand-pareto-sweep-20260426-timeout10m rc=$rc $(date --iso-8601=seconds)" >> '/data/jack.dabrowski/clostera/logs/grand-pareto-sweep-20260426-timeout10m.log'
exit "$rc"

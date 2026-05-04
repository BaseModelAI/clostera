#!/usr/bin/env bash
set -euo pipefail
cd '/data/jack.dabrowski/clostera/repo'
mkdir -p '/data/jack.dabrowski/clostera/results' '/data/jack.dabrowski/clostera/logs' '/data/jack.dabrowski/clostera/tmp/grand-pareto-resweep-20260426-postfaiss'
if [ -f '/data/jack.dabrowski/clostera/venv/bin/activate' ]; then
  source '/data/jack.dabrowski/clostera/venv/bin/activate'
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
echo "started grand-pareto-resweep-20260426-postfaiss $(date --iso-8601=seconds) on $(hostname)" > '/data/jack.dabrowski/clostera/logs/grand-pareto-resweep-20260426-postfaiss.log'
set +e
'taskset' '-c' '0-63' 'python' 'scripts/benchmark_grand_clustering_sweep_cached.py' '--labeled-dataset-dir' '/data/jack.dabrowski/clostera/datasets/labeled/fashion-mnist' '--labeled-dataset-dir' '/data/jack.dabrowski/clostera/datasets/labeled/20newsgroups' '--labeled-dataset-dir' '/data/jack.dabrowski/clostera/datasets/labeled/ag-news' '--labeled-dataset-dir' '/data/jack.dabrowski/clostera/datasets/labeled/dbpedia-14' '--labeled-dataset-dir' '/data/jack.dabrowski/clostera/datasets/labeled/cifar100' '--ann-dataset-path' '/data/jack.dabrowski/clostera/datasets/ann/sift-128-euclidean.hdf5' '--ann-dataset-path' '/data/jack.dabrowski/clostera/datasets/ann/glove-100-angular.hdf5' '--ann-dataset-path' '/data/jack.dabrowski/clostera/datasets/ann/gist-960-euclidean.hdf5' '--output-json' '/data/jack.dabrowski/clostera/results/grand-pareto-resweep-20260426-postfaiss.json' '--hardware-profile' '/data/jack.dabrowski/clostera/results/grand-pareto-resweep-20260426-postfaiss.hardware.json' '--scratch-dir' '/data/jack.dabrowski/clostera/tmp/grand-pareto-resweep-20260426-postfaiss' '--threads' '64' '--sample-rows' '32768' '--train-rows' '16384' '--auto-k-sample-rows' '32768' '--batch-rows' '262144' '--pq-iterations' '8' '--cluster-iterations' '20' '--opq-iterations' '3' '--run-timeout-seconds' '600' '--warmup-runs' '0' '--timed-runs' '1' '--metrics' 'sqeuclidean,cosine' '--simd-mode' 'auto' '--ann-k-grid' '32,64,128,256,512' '--max-ann-exact-k' '128' '--max-large-exact-k' '64' '--large-exact-row-threshold' '500000' '--large-exact-dim-threshold' '512' '--k-multipliers' '0.5' '1.0' '2.0' '4.0' '--variants' 'clostera-dense-exact,clostera-dense-exact-random,clostera-dense-exact-faisslike,clostera-dense-exact-sharded,clostera-dense-exact-row,clostera-dense-exact-blas,clostera-dense-exact-nredo,clostera-dense-exact-bound,clostera-fastest,fastest+pq4-fastscan,quality+adc,quality+adc+nredo,quality+adc+coreset,quality+adc+pq4-fastscan,quality+adc+pq4-fastscan-lut-cluster,quality+hybrid-L4,quality+hybrid-L8,quality+hybrid-L16,quality+hybrid-L4+pq4-fastscan,quality+hybrid-L4+pq4-fastscan-lut-cluster,quality+hybrid-exact,quality+hybrid-exact+flash,quality+hybrid-exact+pdx,quality+hybrid-exact+pdx-prune' '--faiss-methods' 'faiss-kmeans,faiss-pq8,faiss-opq-pq8,faiss-pq4,faiss-opq-pq4' '--auto-codecs' 'clostera-auto-pq8,clostera-auto-pq4-fastscan' >> '/data/jack.dabrowski/clostera/logs/grand-pareto-resweep-20260426-postfaiss.log' 2>&1
rc=$?
set -e
echo "$rc" > '/data/jack.dabrowski/clostera/logs/grand-pareto-resweep-20260426-postfaiss.status'
echo "finished grand-pareto-resweep-20260426-postfaiss rc=$rc $(date --iso-8601=seconds)" >> '/data/jack.dabrowski/clostera/logs/grand-pareto-resweep-20260426-postfaiss.log'
exit "$rc"

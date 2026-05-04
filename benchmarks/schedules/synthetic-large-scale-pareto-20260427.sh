#!/usr/bin/env bash
set -euo pipefail
cd /data/jack.dabrowski/clostera/repo
mkdir -p /data/jack.dabrowski/clostera/results /data/jack.dabrowski/clostera/logs /data/jack.dabrowski/clostera/tmp/synthetic-large-scale-pareto-20260427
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
export OMP_PROC_BIND=spread
export OMP_PLACES=cores
export MKL_NUM_THREADS=64
export MKL_DYNAMIC=FALSE
export BLIS_NUM_THREADS=64
export NUMEXPR_NUM_THREADS=64
export VECLIB_MAXIMUM_THREADS=64
export CLOSTERA_SIMD=auto
export CLOSTERA_CPU_AFFINITY=0-63
echo "started synthetic-large-scale-pareto-20260427 $(date --iso-8601=seconds) on $(hostname)" > /data/jack.dabrowski/clostera/logs/synthetic-large-scale-pareto-20260427.log
echo "running started_at=$(date --iso-8601=seconds) host=$(hostname) pid=$$" > /data/jack.dabrowski/clostera/logs/synthetic-large-scale-pareto-20260427.status
set +e
taskset -c 0-63 python scripts/benchmark_synthetic_large_scale_sweep.py --synthetic-root /home/jack.dabrowski/data/clostera/datasets/synthetic --output-json /data/jack.dabrowski/clostera/results/synthetic-large-scale-pareto-20260427.json --hardware-profile /data/jack.dabrowski/clostera/results/synthetic-large-scale-pareto-20260427.hardware.json --scratch-dir /data/jack.dabrowski/clostera/tmp/synthetic-large-scale-pareto-20260427 --threads 64 --metrics sqeuclidean,cosine --variants clostera-dense-exact,clostera-dense-exact-random,clostera-dense-exact-faisslike,clostera-dense-exact-sharded,clostera-dense-exact-row,clostera-dense-exact-blas,clostera-dense-exact-nredo,clostera-dense-exact-bound,clostera-default,clostera-fastest,fastest+pq4-fastscan,quality+adc,quality+adc+nredo,quality+adc+pq4-fastscan,quality+adc+pq4-fastscan-lut-cluster --faiss-methods faiss-pq8,faiss-opq-pq8,faiss-pq4,faiss-opq-pq4,faiss-kmeans --auto-codecs clostera-auto-default,clostera-auto-pq4-fastscan --k-multipliers 0.25 0.5 1.0 2.0 --max-k 4096 --batch-rows 262144 --eval-batch-rows 65536 --row-timeout-seconds 1800 --billion-row-timeout-seconds 3600 --reconstruction-eval full --mode full --simd-mode auto >> /data/jack.dabrowski/clostera/logs/synthetic-large-scale-pareto-20260427.log 2>&1
rc=$?
set -e
echo "$rc" > /data/jack.dabrowski/clostera/logs/synthetic-large-scale-pareto-20260427.status
echo "finished synthetic-large-scale-pareto-20260427 rc=$rc $(date --iso-8601=seconds)" >> /data/jack.dabrowski/clostera/logs/synthetic-large-scale-pareto-20260427.log
exit "$rc"

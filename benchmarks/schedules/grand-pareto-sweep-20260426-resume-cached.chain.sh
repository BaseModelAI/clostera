#!/usr/bin/env bash
set -euo pipefail
mkdir -p '/data/jack.dabrowski/clostera/logs'
echo "chain-start grand-pareto-sweep-20260426-resume-cached $(date --iso-8601=seconds) on $(hostname)" > '/data/jack.dabrowski/clostera/logs/grand-pareto-sweep-20260426-resume-cached.chain.log'
if [ -f '/data/jack.dabrowski/clostera/logs/frontier-five-datasets-20260426.driver.pid' ]; then
  current_pid="$(cat '/data/jack.dabrowski/clostera/logs/frontier-five-datasets-20260426.driver.pid' || true)"
  if [ -n "$current_pid" ] && ps -p "$current_pid" >/dev/null 2>&1; then
    echo "waiting for frontier-five-datasets-20260426 pid=$current_pid" >> '/data/jack.dabrowski/clostera/logs/grand-pareto-sweep-20260426-resume-cached.chain.log'
    while ps -p "$current_pid" >/dev/null 2>&1; do
      sleep 60
    done
  fi
fi
if [ -f '/data/jack.dabrowski/clostera/logs/frontier-five-datasets-20260426.driver.status' ]; then
  echo "previous-status $(cat '/data/jack.dabrowski/clostera/logs/frontier-five-datasets-20260426.driver.status')" >> '/data/jack.dabrowski/clostera/logs/grand-pareto-sweep-20260426-resume-cached.chain.log'
fi
echo "extracting /data/jack.dabrowski/clostera/tmp/grand-pareto-sweep-20260426-resume-cached.code.tgz" >> '/data/jack.dabrowski/clostera/logs/grand-pareto-sweep-20260426-resume-cached.chain.log'
tar -xzf '/data/jack.dabrowski/clostera/tmp/grand-pareto-sweep-20260426-resume-cached.code.tgz' -C '/data/jack.dabrowski/clostera/repo'
cd '/data/jack.dabrowski/clostera/repo'
if [ -f '/data/jack.dabrowski/clostera/venv/bin/activate' ]; then
  source '/data/jack.dabrowski/clostera/venv/bin/activate'
fi
if [ -f "$HOME/.cargo/env" ]; then
  source "$HOME/.cargo/env"
fi
echo "building clostera release extension" >> '/data/jack.dabrowski/clostera/logs/grand-pareto-sweep-20260426-resume-cached.chain.log'
if command -v maturin >/dev/null 2>&1; then
  maturin develop --release --quiet >> '/data/jack.dabrowski/clostera/logs/grand-pareto-sweep-20260426-resume-cached.chain.log' 2>&1
else
  python -m maturin develop --release --quiet >> '/data/jack.dabrowski/clostera/logs/grand-pareto-sweep-20260426-resume-cached.chain.log' 2>&1
fi
echo "launching /data/jack.dabrowski/clostera/repo/benchmarks/schedules/grand-pareto-sweep-20260426-resume-cached.sh" >> '/data/jack.dabrowski/clostera/logs/grand-pareto-sweep-20260426-resume-cached.chain.log'
set +e
bash '/data/jack.dabrowski/clostera/repo/benchmarks/schedules/grand-pareto-sweep-20260426-resume-cached.sh' >> '/data/jack.dabrowski/clostera/logs/grand-pareto-sweep-20260426-resume-cached.chain.log' 2>&1
rc=$?
set -e
echo "$rc" > '/data/jack.dabrowski/clostera/logs/grand-pareto-sweep-20260426-resume-cached.chain.status'
echo "chain-finished grand-pareto-sweep-20260426-resume-cached rc=$rc $(date --iso-8601=seconds)" >> '/data/jack.dabrowski/clostera/logs/grand-pareto-sweep-20260426-resume-cached.chain.log'
exit "$rc"

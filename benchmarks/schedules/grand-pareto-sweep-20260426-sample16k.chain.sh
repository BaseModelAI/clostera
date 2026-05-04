#!/usr/bin/env bash
set -euo pipefail
mkdir -p '/benchmark/clostera/logs'
echo "chain-start grand-pareto-sweep-20260426-sample16k $(date --iso-8601=seconds) on $(hostname)" > '/benchmark/clostera/logs/grand-pareto-sweep-20260426-sample16k.chain.log'
if [ -f '/benchmark/clostera/logs/frontier-five-datasets-20260426.driver.pid' ]; then
  current_pid="$(cat '/benchmark/clostera/logs/frontier-five-datasets-20260426.driver.pid' || true)"
  if [ -n "$current_pid" ] && ps -p "$current_pid" >/dev/null 2>&1; then
    echo "waiting for frontier-five-datasets-20260426 pid=$current_pid" >> '/benchmark/clostera/logs/grand-pareto-sweep-20260426-sample16k.chain.log'
    while ps -p "$current_pid" >/dev/null 2>&1; do
      sleep 60
    done
  fi
fi
if [ -f '/benchmark/clostera/logs/frontier-five-datasets-20260426.driver.status' ]; then
  echo "previous-status $(cat '/benchmark/clostera/logs/frontier-five-datasets-20260426.driver.status')" >> '/benchmark/clostera/logs/grand-pareto-sweep-20260426-sample16k.chain.log'
fi
echo "extracting /benchmark/clostera/tmp/grand-pareto-sweep-20260426-sample16k.code.tgz" >> '/benchmark/clostera/logs/grand-pareto-sweep-20260426-sample16k.chain.log'
tar -xzf '/benchmark/clostera/tmp/grand-pareto-sweep-20260426-sample16k.code.tgz' -C '/benchmark/clostera/repo'
cd '/benchmark/clostera/repo'
if [ -f '/benchmark/clostera/venv/bin/activate' ]; then
  source '/benchmark/clostera/venv/bin/activate'
fi
if [ -f "$HOME/.cargo/env" ]; then
  source "$HOME/.cargo/env"
fi
echo "building clostera release extension" >> '/benchmark/clostera/logs/grand-pareto-sweep-20260426-sample16k.chain.log'
if command -v maturin >/dev/null 2>&1; then
  maturin develop --release --quiet >> '/benchmark/clostera/logs/grand-pareto-sweep-20260426-sample16k.chain.log' 2>&1
else
  python -m maturin develop --release --quiet >> '/benchmark/clostera/logs/grand-pareto-sweep-20260426-sample16k.chain.log' 2>&1
fi
echo "launching /benchmark/clostera/repo/benchmarks/schedules/grand-pareto-sweep-20260426-sample16k.sh" >> '/benchmark/clostera/logs/grand-pareto-sweep-20260426-sample16k.chain.log'
set +e
bash '/benchmark/clostera/repo/benchmarks/schedules/grand-pareto-sweep-20260426-sample16k.sh' >> '/benchmark/clostera/logs/grand-pareto-sweep-20260426-sample16k.chain.log' 2>&1
rc=$?
set -e
echo "$rc" > '/benchmark/clostera/logs/grand-pareto-sweep-20260426-sample16k.chain.status'
echo "chain-finished grand-pareto-sweep-20260426-sample16k rc=$rc $(date --iso-8601=seconds)" >> '/benchmark/clostera/logs/grand-pareto-sweep-20260426-sample16k.chain.log'
exit "$rc"

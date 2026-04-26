#!/usr/bin/env bash
set -euo pipefail
mkdir -p '/data/jack.dabrowski/clostera/logs'
echo "chain-start grand-pareto-resweep-20260426-postfaiss $(date --iso-8601=seconds) on $(hostname)" > '/data/jack.dabrowski/clostera/logs/grand-pareto-resweep-20260426-postfaiss.chain.log'
if [ -f '/data/jack.dabrowski/clostera/logs/grand-pareto-sweep-20260426-timeout10m.driver.pid' ]; then
  current_pid="$(cat '/data/jack.dabrowski/clostera/logs/grand-pareto-sweep-20260426-timeout10m.driver.pid' || true)"
  if [ -n "$current_pid" ] && ps -p "$current_pid" >/dev/null 2>&1; then
    echo "waiting for grand-pareto-sweep-20260426-timeout10m pid=$current_pid" >> '/data/jack.dabrowski/clostera/logs/grand-pareto-resweep-20260426-postfaiss.chain.log'
    while ps -p "$current_pid" >/dev/null 2>&1; do
      sleep 60
    done
  fi
fi
if [ -f '/data/jack.dabrowski/clostera/logs/grand-pareto-sweep-20260426-timeout10m.driver.status' ]; then
  echo "previous-status $(cat '/data/jack.dabrowski/clostera/logs/grand-pareto-sweep-20260426-timeout10m.driver.status')" >> '/data/jack.dabrowski/clostera/logs/grand-pareto-resweep-20260426-postfaiss.chain.log'
fi
echo "extracting /data/jack.dabrowski/clostera/tmp/grand-pareto-resweep-20260426-postfaiss.code.tgz" >> '/data/jack.dabrowski/clostera/logs/grand-pareto-resweep-20260426-postfaiss.chain.log'
tar -xzf '/data/jack.dabrowski/clostera/tmp/grand-pareto-resweep-20260426-postfaiss.code.tgz' -C '/data/jack.dabrowski/clostera/repo'
cd '/data/jack.dabrowski/clostera/repo'
if [ -f '/data/jack.dabrowski/clostera/venv/bin/activate' ]; then
  source '/data/jack.dabrowski/clostera/venv/bin/activate'
fi
if [ -f "$HOME/.cargo/env" ]; then
  source "$HOME/.cargo/env"
fi
echo "building clostera release extension" >> '/data/jack.dabrowski/clostera/logs/grand-pareto-resweep-20260426-postfaiss.chain.log'
if command -v maturin >/dev/null 2>&1; then
  maturin develop --release --quiet >> '/data/jack.dabrowski/clostera/logs/grand-pareto-resweep-20260426-postfaiss.chain.log' 2>&1
else
  python -m maturin develop --release --quiet >> '/data/jack.dabrowski/clostera/logs/grand-pareto-resweep-20260426-postfaiss.chain.log' 2>&1
fi
echo "launching /data/jack.dabrowski/clostera/repo/benchmarks/schedules/grand-pareto-resweep-20260426-postfaiss.sh" >> '/data/jack.dabrowski/clostera/logs/grand-pareto-resweep-20260426-postfaiss.chain.log'
set +e
bash '/data/jack.dabrowski/clostera/repo/benchmarks/schedules/grand-pareto-resweep-20260426-postfaiss.sh' >> '/data/jack.dabrowski/clostera/logs/grand-pareto-resweep-20260426-postfaiss.chain.log' 2>&1
rc=$?
set -e
echo "$rc" > '/data/jack.dabrowski/clostera/logs/grand-pareto-resweep-20260426-postfaiss.chain.status'
echo "chain-finished grand-pareto-resweep-20260426-postfaiss rc=$rc $(date --iso-8601=seconds)" >> '/data/jack.dabrowski/clostera/logs/grand-pareto-resweep-20260426-postfaiss.chain.log'
exit "$rc"

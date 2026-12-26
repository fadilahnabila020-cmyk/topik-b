#!/usr/bin/env bash
# Laptop utama:  bash klaster/scheduler.sh <IP-laptop-ini>
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
echo "Scheduler jalan. JANGAN tutup jendela ini. Berhenti: Ctrl+C"
exec ${PY:-.venv/bin/python} -m dask scheduler --host "$1" --port 8786 --dashboard-address 127.0.0.1:8787

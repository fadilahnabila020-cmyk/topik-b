#!/usr/bin/env bash
# Setiap laptop:  bash klaster/worker.sh <IP-scheduler> <nama> <jumlah-worker>
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
IP=$(ip route get "$1" | grep -oP 'src \K\S+')
echo "Worker $2 ($IP) -> $1. JANGAN tutup jendela ini. Berhenti: Ctrl+C"
exec ${PY:-.venv/bin/python} -m dask worker "tcp://$1:8786" --host "$IP" --name "$2" \
  --nworkers "$3" --nthreads 1 --memory-limit 0 --no-dashboard --local-directory /tmp

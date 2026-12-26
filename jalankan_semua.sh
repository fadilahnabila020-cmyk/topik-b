#!/usr/bin/env bash
# Mengulang seluruh eksperimen Topik B dari awal:  bash jalankan_semua.sh
set -euo pipefail
cd "$(dirname "$0")"
uv sync --frozen
if [ ! -f data/verified/topik_b/smsa_train.tsv ]; then
  uv run python data/download_verified_datasets.py freeze --topik B --force
fi
uv run python data/download_verified_datasets.py verify --topik B
uv run python src/train_model.py
uv run pytest tests -q
uv run python bench/run_bench.py --profil penuh \
  --ulang pandas joblib dask-threads dask-processes dask-distributed
uv run python bench/komponen.py
uv run python results/buat_grafik.py

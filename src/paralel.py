"""Versi paralel pipeline Topik B: joblib dan Dask.

Semua versi memakai `proses_chunk` dan `agregasi` yang sama dengan baseline
sekuensial (src/pipeline.py), sehingga hasilnya harus identik.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import logging
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dask.dataframe as dd
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.pipeline import agregasi, path_data, proses_chunk, urutkan

_META = None


def jalankan_joblib(ukuran: int, p: int, partisi: int = 8, backend: str = "loky"):
    """CSV dibaca sekali, dibagi `partisi` potongan, lalu diproses oleh p worker."""
    df = pd.read_csv(path_data(ukuran))
    indeks = np.array_split(np.arange(len(df)), partisi)
    potongan = [df.iloc[i] for i in indeks if len(i)]
    hasil = Parallel(n_jobs=p, backend=backend)(delayed(proses_chunk)(c) for c in potongan)
    gabung = urutkan(pd.concat(hasil, ignore_index=True))
    return gabung, agregasi(gabung)


def _meta():
    """Skema keluaran proses_chunk (diperlukan Dask), dibuat dari 5 baris contoh."""
    global _META
    if _META is None:
        contoh = pd.read_csv(path_data(685), nrows=5)
        _META = proses_chunk(contoh).iloc[:0]
    return _META


def buat_ddf(ukuran: int, partisi: int):
    """Baca CSV secara paralel dengan jumlah partisi persis `partisi`."""
    path = path_data(ukuran)
    blocksize = max(1024, path.stat().st_size // partisi)
    ddf = dd.read_csv(str(path), blocksize=blocksize)
    if ddf.npartitions != partisi:
        ddf = ddf.repartition(npartitions=partisi)
    return ddf


def jalankan_dask(ukuran: int, p: int, scheduler: str = "threads", partisi: int = 8, client=None):
    """scheduler: 'threads' atau 'processes'. Bila `client` diberikan (klaster
    terdistribusi lokal), `scheduler` dan `p` diabaikan."""
    ddf = buat_ddf(ukuran, partisi)
    lazy = ddf.map_partitions(proses_chunk, meta=_meta())
    if client is not None:
        df = lazy.compute(scheduler=client)
    else:
        # chunksize=1: scheduler "processes" bawaannya mengirim 6 task per paket, sehingga
        # 8 partisi hanya memakai 2 worker berapa pun p. Dengan 1 task per paket, p worker terpakai.
        opsi = {"chunksize": 1} if scheduler == "processes" else {}
        df = lazy.compute(scheduler=scheduler, num_workers=p, **opsi)
    gabung = urutkan(df.reset_index(drop=True))
    return gabung, agregasi(gabung)


def buat_cluster(p: int):
    """Dask Distributed lokal: p proses worker, 1 thread per worker.
    Dashboard dimatikan dan hanya mendengarkan 127.0.0.1 (aman).

    memory_limit=0: batas RAM per worker dimatikan. Bawaan Dask membagi RAM rata
    ke p worker (6 GB / 8 = +-740 MB), sehingga pada 500.000 baris worker dimatikan
    berulang kali dan komputasi tidak pernah selesai. joblib dan Dask processes
    juga tidak dibatasi, jadi perbandingannya setara."""
    from dask.distributed import Client, LocalCluster

    cluster = LocalCluster(n_workers=p, threads_per_worker=1, processes=True,
                           host="127.0.0.1", dashboard_address=None,
                           silence_logs=logging.ERROR,
                           memory_limit=0)
    return cluster, Client(cluster)

"""Uji kebenaran versi paralel: hasil harus IDENTIK dengan baseline sekuensial
(assert_frame_equal setelah diurutkan dengan kunci yang sama; label sentimen sama)."""
import pytest
from pandas.testing import assert_frame_equal

from src.paralel import buat_cluster, jalankan_dask, jalankan_joblib
from src.pipeline import jalankan_sekuensial


@pytest.fixture(scope="module")
def referensi():
    return {u: jalankan_sekuensial(u) for u in (685, 10_000)}


def _cocok(hasil, ref):
    baris, agg = hasil
    baris_ref, agg_ref = ref
    assert_frame_equal(baris, baris_ref)
    assert_frame_equal(agg, agg_ref)
    assert (baris["sentimen_pred"] == baris_ref["sentimen_pred"]).all()


@pytest.mark.parametrize("ukuran", [685, 10_000])
@pytest.mark.parametrize("p", [1, 2])
def test_joblib(referensi, ukuran, p):
    _cocok(jalankan_joblib(ukuran, p, partisi=8), referensi[ukuran])


@pytest.mark.parametrize("ukuran", [685, 10_000])
@pytest.mark.parametrize("partisi", [2, 8, 32])
def test_dask_threads(referensi, ukuran, partisi):
    _cocok(jalankan_dask(ukuran, 2, "threads", partisi), referensi[ukuran])


@pytest.mark.parametrize("partisi", [2, 8])
def test_dask_processes(referensi, partisi):
    _cocok(jalankan_dask(685, 2, "processes", partisi), referensi[685])


def test_dask_processes_memakai_p_worker(monkeypatch):
    """p worker harus benar-benar bekerja (bukan hanya 2 karena chunksize bawaan Dask)."""
    import dask.multiprocessing as dm
    dipakai = []
    asli = dm.get

    def rekam(*a, **k):
        dipakai.append((k.get("num_workers"), k.get("chunksize")))
        return asli(*a, **k)

    monkeypatch.setitem(__import__("dask.base", fromlist=["named_schedulers"]).named_schedulers,
                        "processes", rekam)
    jalankan_dask(685, 4, "processes", 8)
    assert dipakai == [(4, 1)]


def test_dask_distributed(referensi):
    cluster, client = buat_cluster(2)
    try:
        for partisi in (2, 8, 32):
            _cocok(jalankan_dask(685, 2, None, partisi, client=client), referensi[685])
        _cocok(jalankan_dask(10_000, 2, None, 8, client=client), referensi[10_000])
    finally:
        client.close()
        cluster.close()

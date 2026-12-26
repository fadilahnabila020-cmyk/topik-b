"""Uji kebenaran baseline sekuensial Topik B."""
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.pipeline import (KOLOM_HASIL, LABELS, agregasi, bersihkan_teks,
                          jalankan_sekuensial, path_data, proses_chunk, urutkan)


def test_bersihkan_teks():
    assert bersihkan_teks("  Enak BANGET!!  harga-nya, murah. ") == "enak banget harga nya murah"
    assert bersihkan_teks("a\t\nb") == "a b"


def test_hasil_lengkap_dan_valid():
    baris, agg = jalankan_sekuensial(685)
    assert list(baris.columns) == KOLOM_HASIL
    assert len(baris) == 685
    assert baris["responden_id"].is_unique
    assert set(baris["sentimen_pred"]) <= set(LABELS)
    assert baris["komentar_bersih"].str.len().min() > 0


def test_agregasi_konsisten():
    baris, agg = jalankan_sekuensial(685)
    assert agg["jumlah"].sum() == len(baris)
    n_sent = agg[[f"n_{c}" for c in LABELS]].sum(axis=1)
    assert (n_sent == agg["jumlah"]).all()
    assert agg["sum_materi"].sum() == baris["skor_materi"].sum()


def test_deterministik():
    a, agg_a = jalankan_sekuensial(685)
    b, agg_b = jalankan_sekuensial(685)
    assert_frame_equal(a, b)
    assert_frame_equal(agg_a, agg_b)


@pytest.mark.parametrize("k", [2, 8, 32])
def test_potongan_sama_dengan_sekali_jalan(k):
    """Dasar kebenaran versi paralel: memproses k potongan lalu digabung
    harus identik dengan memproses seluruh data sekaligus."""
    df = pd.read_csv(path_data(685))
    penuh = urutkan(proses_chunk(df))
    potongan = [proses_chunk(df.iloc[i::k]) for i in range(k)]
    gabung = urutkan(pd.concat(potongan, ignore_index=True))
    assert_frame_equal(penuh, gabung)
    assert_frame_equal(agregasi(penuh), agregasi(gabung))

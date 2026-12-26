"""Pipeline ETL + analisis sentimen Topik B (versi SEKUENSIAL = baseline).

Tahapan:
  1. Baca CSV evaluasi.
  2. Bersihkan data (validasi skor 1-5, rapikan teks komentar).
  3. Prediksi sentimen komentar (TF-IDF + Logistic Regression, hasil latihan SmSA train).
  4. Agregasi per jurusan.

Fungsi `proses_chunk` dan `agregasi` dipakai ulang oleh versi paralel
(joblib / Dask) supaya hasilnya bisa dibandingkan baris demi baris.
"""
import os

# Kunci thread pustaka numerik SEBELUM numpy/scikit-learn diimpor (TOR Bag. 4 butir 2).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import re
import time
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "verified" / "topik_b"
MODEL_PATH = ROOT / "results" / "model_sentimen.joblib"

UKURAN_VALID = (685, 10_000, 100_000, 500_000)
LABELS = ["negative", "neutral", "positive"]
KOLOM_HASIL = ["responden_id", "jurusan", "skor_materi", "skor_penyampaian",
               "komentar_bersih", "sentimen_pred"]
BATCH_PREDIKSI = 20_000  # membatasi memori saat TF-IDF; hasil tidak berubah

_RE_NON_ALNUM = re.compile(r"[^a-z0-9\s]")
_RE_SPASI = re.compile(r"\s+")


def path_data(ukuran: int) -> Path:
    """Lokasi file CSV untuk ukuran data tertentu."""
    if ukuran not in UKURAN_VALID:
        raise ValueError(f"Ukuran harus salah satu dari {UKURAN_VALID}")
    nama = "evaluasi_sintetis_685.csv" if ukuran == 685 else f"evaluasi_benchmark_{ukuran}.csv"
    return DATA_DIR / nama


def bersihkan_teks(teks: str) -> str:
    """Huruf kecil, buang tanda baca, rapikan spasi."""
    teks = _RE_NON_ALNUM.sub(" ", str(teks).lower())
    return _RE_SPASI.sub(" ", teks).strip()


@lru_cache(maxsize=1)
def muat_model():
    """Model dimuat sekali per proses (cache), bukan sekali per pemanggilan."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model belum ada: {MODEL_PATH}. Jalankan: uv run python src/train_model.py")
    return joblib.load(MODEL_PATH)


def prediksi_sentimen(teks_bersih: list) -> list:
    model = muat_model()
    hasil = []
    with threadpool_limits(limits=1):  # BLAS/OpenMP 1 thread di setiap worker
        for i in range(0, len(teks_bersih), BATCH_PREDIKSI):
            hasil.extend(model.predict(teks_bersih[i:i + BATCH_PREDIKSI]).tolist())
    return hasil


def proses_chunk(df: pd.DataFrame) -> pd.DataFrame:
    """Bersihkan + prediksi sentimen untuk satu potongan data (unit kerja paralel)."""
    df = df.dropna(subset=["responden_id", "jurusan", "skor_materi",
                           "skor_penyampaian", "komentar_terbuka"]).copy()
    df = df[df["skor_materi"].between(1, 5) & df["skor_penyampaian"].between(1, 5)].copy()
    df["jurusan"] = df["jurusan"].str.strip()
    df["komentar_bersih"] = df["komentar_terbuka"].map(bersihkan_teks)
    df = df[df["komentar_bersih"] != ""].copy()
    df["sentimen_pred"] = prediksi_sentimen(df["komentar_bersih"].tolist())
    out = df[KOLOM_HASIL].reset_index(drop=True)
    # tipe data baku, agar hasil dari pandas / joblib / Dask sama persis
    for kolom in ("responden_id", "skor_materi", "skor_penyampaian"):
        out[kolom] = out[kolom].astype("int64")
    for kolom in ("jurusan", "komentar_bersih", "sentimen_pred"):
        out[kolom] = out[kolom].astype(str)
    return out


def agregasi(df: pd.DataFrame) -> pd.DataFrame:
    """Ringkasan per jurusan. Memakai jumlah bilangan bulat, lalu dibagi, sehingga
    hasilnya identik berapa pun potongan datanya."""
    out = df.groupby("jurusan").agg(
        jumlah=("responden_id", "size"),
        sum_materi=("skor_materi", "sum"),
        sum_penyampaian=("skor_penyampaian", "sum"),
    )
    out["rata_materi"] = out["sum_materi"] / out["jumlah"]
    out["rata_penyampaian"] = out["sum_penyampaian"] / out["jumlah"]
    sent = pd.crosstab(df["jurusan"], df["sentimen_pred"]).reindex(columns=LABELS, fill_value=0)
    sent.columns = [f"n_{c}" for c in LABELS]
    return out.join(sent).sort_index()


def urutkan(df: pd.DataFrame) -> pd.DataFrame:
    """Urutan baku (kunci sama) sebelum dibandingkan dengan assert_frame_equal."""
    return df.sort_values("responden_id").reset_index(drop=True)


def jalankan_sekuensial(ukuran: int):
    """Baseline: Pandas murni, satu proses. Mengembalikan (tabel_baris, tabel_agregat)."""
    df = pd.read_csv(path_data(ukuran))
    hasil = urutkan(proses_chunk(df))
    return hasil, agregasi(hasil)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Jalankan pipeline sekuensial (baseline)")
    ap.add_argument("--ukuran", type=int, default=685, choices=UKURAN_VALID)
    a = ap.parse_args()
    muat_model()  # pemuatan model dipisah dari waktu inti (warm-up)
    t0 = time.perf_counter()
    baris, agg = jalankan_sekuensial(a.ukuran)
    dt = time.perf_counter() - t0
    print(agg.to_string())
    print(f"\nukuran={a.ukuran}  baris_hasil={len(baris)}  waktu={dt:.3f} detik")

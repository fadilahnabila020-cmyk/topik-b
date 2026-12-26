"""Ukur waktu tiap komponen pipeline (bahan menjawab: apa yang menentukan titik impas?).

    uv run python bench/komponen.py

Semua komponen diukur sekuensial di satu proses, 5 run per ukuran setelah warm-up.
Keluaran: results/komponen_mentah.csv (semua run) dan results/tabel_komponen.csv (median).
"""
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.pipeline import (UKURAN_VALID, agregasi, bersihkan_teks, muat_model,
                          path_data, prediksi_sentimen, proses_chunk, urutkan)
import numpy as np
import pandas as pd

PARTISI, ULANGAN = 8, 5


def ukur(f):
    t0 = time.perf_counter()
    hasil = f()
    return hasil, time.perf_counter() - t0


def bolak_balik(potongan):
    for x in potongan:
        pickle.loads(pickle.dumps(x, protocol=pickle.HIGHEST_PROTOCOL))


def satu_run(u):
    w = {}
    df, w["baca_csv"] = ukur(lambda: pd.read_csv(path_data(u)))
    bersih, w["bersihkan_teks"] = ukur(lambda: df["komentar_terbuka"].map(bersihkan_teks).tolist())
    _, w["prediksi_sentimen"] = ukur(lambda: prediksi_sentimen(bersih))
    masuk = [df.iloc[i] for i in np.array_split(np.arange(len(df)), PARTISI)]
    keluar = [proses_chunk(c) for c in masuk]  # tidak diukur
    _, w["gabung_urut_agregasi"] = ukur(lambda: agregasi(urutkan(pd.concat(keluar, ignore_index=True))))
    _, w["serialisasi_masukan"] = ukur(lambda: bolak_balik(masuk))
    _, w["serialisasi_hasil"] = ukur(lambda: bolak_balik(keluar))
    return w


if __name__ == "__main__":
    muat_model()
    satu_run(685)  # warm-up, tidak dicatat
    baris = []
    for u in UKURAN_VALID:
        for r in range(1, ULANGAN + 1):
            baris += [dict(ukuran=u, run=r, komponen=k, waktu_detik=round(t, 6)) for k, t in satu_run(u).items()]
            print(f"  ukuran={u:>7}  run {r} selesai", flush=True)
    d = pd.DataFrame(baris)
    d.to_csv(ROOT / "results" / "komponen_mentah.csv", index=False)
    t = d.pivot_table(index="komponen", columns="ukuran", values="waktu_detik", aggfunc="median", sort=False)
    t.round(6).to_csv(ROOT / "results" / "tabel_komponen.csv")
    print("\nWaktu median (detik):\n" + t.round(4).to_string())
    print("\nSELESAI")

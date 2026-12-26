# Pipeline ETL dan Analisis Sentimen Data Evaluasi

Proyek Akhir Pemrograman Paralel, Topik B. Perbandingan Pandas, joblib, dan Dask.

**Anggota kelompok (Teknik Komputer, Universitas Andalas):**

| NIM | Nama | Laptop |
|---|---|---|
| 2411512012 | Nabila Fadilah | Laptop 1 (utama) |
| 2411511006 | Rasya Ramadhani | Laptop 2 |
| 2411513036 | Dzikra Bintang Parmato Sidi | Laptop 3 |

## Spesifikasi Laptop

| | Laptop 1 (utama) | Laptop 2 | Laptop 3 |
|---|---|---|---|
| CPU | Intel Core i5-1335U | Intel Core i3-1215U | Intel Core 7 150U |
| Core fisik/logis | 10/12 | 6/8 | 10/12 |
| RAM (batas WSL2) | 8 GB (6 GB) | 8 GB (6 GB) | 16 GB (6 GB) |
| OS | Windows 11, WSL2 Ubuntu | Windows 11, WSL2 Ubuntu | Windows 11, WSL2 Ubuntu |
| Python | 3.12.3, GIL aktif | 3.12.3, GIL aktif | 3.12.3, GIL aktif |

- Pustaka utama: pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, dask/distributed 2026.11.0, joblib 1.6.0. Versi lengkap dikunci di `uv.lock`.
- Laptop 1 memakai mode Best Performance dengan charger tercolok. Thermal throttling tidak dipantau.
- Thread BLAS/OpenMP dikunci 1 per worker.

## Topologi Klaster

```text
              Laptop 1 (utama)
           scheduler + 3 worker
              10.64.142.199
                    |
           Hotspot ponsel (Wi-Fi)
             /              \
       Laptop 2            Laptop 3
       1 worker            1 worker
    10.64.142.235       10.64.142.186
```

| Ping dari Laptop 1 (50 paket) | Rata-rata ± mdev |
|---|---|
| Ke Laptop 2 | 73,0 ± 42,6 ms |
| Ke Laptop 3 | 14,4 ± 17,3 ms |

Nama worker di log dan screenshot: `nabila` = Laptop 1, `caca` = Laptop 2, `dzikra` = Laptop 3.

## Isi Repositori

| Folder/file | Isi |
|---|---|
| `src/` | Kode sekuensial, kode paralel, dan pelatihan model |
| `tests/` | Uji kriteria kebenaran |
| `bench/` | Skrip pengukuran |
| `klaster/` | Skrip scheduler dan worker |
| `results/` | Log CSV mentah, tabel, grafik, dan skrip pembuat grafik |
| `data/` | Skrip generator dan verifikasi data |
| `uv.lock`, `requirements.txt` | Daftar versi pustaka |

## Cara Menjalankan

Jalankan di Linux atau WSL2 yang sudah terpasang [uv](https://docs.astral.sh/uv/).

Semua eksperimen di satu laptop:

```bash
bash jalankan_semua.sh
```

Uji kebenaran saja (setelah data dan model dibuat oleh perintah di atas):

```bash
uv run pytest tests -q
```

Membuat ulang tabel dan grafik dari log CSV:

```bash
uv run python results/buat_grafik.py
```

### Uji klaster (Iso-Core)

Ketiga laptop harus berada di jaringan yang sama dan memakai kode, data, model, dan versi pustaka yang sama. Ganti alamat IP sesuai jaringan yang dipakai.

```bash
# Laptop 1, jendela pertama
bash klaster/scheduler.sh 10.64.142.199

# Laptop 1, jendela kedua
bash klaster/worker.sh 10.64.142.199 nabila 3

# Laptop 2
bash klaster/worker.sh 10.64.142.199 caca 1

# Laptop 3
bash klaster/worker.sh 10.64.142.199 dzikra 1

# Laptop 1, jendela ketiga
uv run python bench/iso_core.py 10.64.142.199
```

## Data

- Komentar berasal dari korpus IndoNLU SmSA. Data benchmark dibangkitkan dengan `download_verified_datasets.py` v2.0.0 dari dosen, seed 2026.
- Semua data evaluasi yang dipakai adalah data sintetis, termasuk ukuran 685 baris. Data institusi yang asli tidak kami terima dan tidak ada di repositori ini.
- Folder data beku dari dosen tidak kami terima, sehingga kesamaan data kami dengan data beku tersebut tidak dapat dipastikan.

Sumber dataset: B. Wilie et al., "IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding," AACL-IJCNLP 2020. https://aclanthology.org/2020.aacl-main.85/

## Hasil Singkat

Waktu median 5 run dan peak RAM pada 500.000 baris:

| Pendekatan | Worker | Waktu (detik) | Peak RAM (MB) |
|---|---|---|---|
| Pandas | 1 | 13,15 | 897 |
| joblib | 8 | 5,38 | 3.183 |
| Dask threads | 8 | 13,12 | 1.149 |
| Dask processes | 8 | 24,12 | 4.149 |
| Dask distributed | 8 | 7,38 | 3.587 |

- Hasil semua versi paralel identik dengan versi sekuensial (84 skenario).
- Dask distributed dengan 8 worker mulai lebih cepat dari Pandas pada sekitar 5.300 baris.
- Uji Iso-Core 500.000 baris: satu laptop 7,99 detik, tiga laptop 27,15 detik.
- Akurasi model 81% pada 500 baris data uji SmSA asli.

## Keterbatasan

- Klaster terdiri dari tiga laptop dengan spesifikasi berbeda, sehingga uji Iso-Core memakai 3 proses, bukan 4.
- Klaster memakai hotspot ponsel dan baru dirakit pada 26 Desember 2026.
- Vivado masih terbuka di Laptop 3 saat uji klaster.
- Frekuensi CPU dicatat dari dalam WSL2 dan nilainya tetap, sehingga perubahan frekuensi tidak teramati.

## Penggunaan AI

Kode, uji, skrip pengukuran, dan README ini dibuat dengan bantuan Claude (Anthropic). AI juga membantu menyusun paper dan merapikan kalimat berdasarkan jawaban penulis. Semua angka berasal dari pengukuran di laptop penulis.

"""Harness pengukuran Topik B: satu perintah menjalankan semua eksperimen.

    uv run python bench/run_bench.py --profil penuh

Aturan yang dipenuhi (TOR Bag. 4):
  - thread BLAS/OpenMP dikunci = 1 (env + threadpoolctl di worker)
  - warm-up dan cold-start dicatat TERPISAH dari waktu inti
  - >= 5 run per skenario setelah warm-up, semua run mentah disimpan ke CSV
  - waktu: time.perf_counter(); peak RAM: psutil (proses induk + semua proses anak)
  - setiap skenario dicek identik dengan hasil sekuensial (hash seluruh baris)
  - setiap skenario berjalan di PROSES BARU, sehingga peak RAM tidak tercemar
    sisa worker/memori dari skenario sebelumnya
Keluaran: results/hasil_mentah.csv, results/cold_start.csv, results/lingkungan.json
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import gc
import json
import platform
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import psutil
from pandas.testing import assert_frame_equal

from src import paralel
from src.pipeline import MODEL_PATH, UKURAN_VALID, jalankan_sekuensial, muat_model

HASIL = ROOT / "results" / "hasil_mentah.csv"
COLD = ROOT / "results" / "cold_start.csv"
LINGK = ROOT / "results" / "lingkungan.json"
REF = ROOT / "results" / "referensi_hash.json"
KOLOM_HASIL = ["waktu_utc", "pendekatan", "p", "partisi", "ukuran", "fase", "run",
               "waktu_detik", "peak_ram_mb", "ram_awal_mb", "identik"]
KOLOM_COLD = ["waktu_utc", "komponen", "pendekatan", "p", "waktu_detik"]
MB = 1024 * 1024


# ----------------------------------------------------------------------------
# RAM: proses induk + semua proses anak (psutil)
# ----------------------------------------------------------------------------
def rss_pohon() -> int:
    induk = psutil.Process()
    total = 0
    for proc in [induk] + induk.children(recursive=True):
        try:
            total += proc.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total


class PemantauRAM:
    def __init__(self, interval: float = 0.05):
        self.interval, self.puncak = interval, 0
        self._henti = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._henti.is_set():
            self.puncak = max(self.puncak, rss_pohon())
            self._henti.wait(self.interval)

    def __enter__(self):
        self.puncak = rss_pohon()
        self._t.start()
        return self

    def __exit__(self, *a):
        self.puncak = max(self.puncak, rss_pohon())
        self._henti.set()
        self._t.join()


# ----------------------------------------------------------------------------
# Skenario
# ----------------------------------------------------------------------------
def daftar_skenario(profil: str):
    """(pendekatan, p, partisi). Partisi/potongan baku = 8."""
    if profil == "uji":
        ps = (1, 2)
        s = [("pandas", 1, None)]
        for nama in ("joblib", "dask-threads", "dask-processes", "dask-distributed"):
            s += [(nama, p, 8) for p in ps]
        return s
    ps = (1, 2, 4, 8)
    s = [("pandas", 1, None)]
    for nama in ("joblib", "dask-threads", "dask-processes", "dask-distributed"):
        s += [(nama, p, 8) for p in ps]
    for part in (2, 32):  # variasi partisi Dask (8 sudah ada di atas)
        s += [("dask-threads", 4, part), ("dask-distributed", 4, part)]
    return s


def jalankan_satu(pendekatan, ukuran, p, partisi, client=None):
    if pendekatan == "pandas":
        return jalankan_sekuensial(ukuran)
    if pendekatan == "joblib":
        return paralel.jalankan_joblib(ukuran, p, partisi)
    if pendekatan == "dask-threads":
        return paralel.jalankan_dask(ukuran, p, "threads", partisi)
    if pendekatan == "dask-processes":
        return paralel.jalankan_dask(ukuran, p, "processes", partisi)
    if pendekatan == "dask-distributed":
        return paralel.jalankan_dask(ukuran, p, None, partisi, client=client)
    raise ValueError(pendekatan)


def sidik(hasil) -> dict:
    """Sidik jari hasil: hash seluruh baris + hash tabel agregat."""
    baris, agg = hasil
    return {
        "baris": str(int(pd.util.hash_pandas_object(baris, index=False).sum()) % (2 ** 64)),
        "agregat": str(int(pd.util.hash_pandas_object(agg, index=True).sum()) % (2 ** 64)),
    }


def muat_referensi() -> dict:
    return json.loads(REF.read_text()) if REF.exists() else {}


def simpan_referensi(ref: dict):
    REF.write_text(json.dumps(ref, indent=2))


# ----------------------------------------------------------------------------
# CSV
# ----------------------------------------------------------------------------
def tulis_baris(path: Path, kolom: list, baris: dict):
    baru = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=kolom)
        if baru:
            w.writeheader()
        w.writerow(baris)
        f.flush()


def sudah_selesai(pendekatan, p, partisi, ukuran, reps) -> bool:
    if not HASIL.exists():
        return False
    df = pd.read_csv(HASIL)
    m = ((df["pendekatan"] == pendekatan) & (df["p"] == p) & (df["ukuran"] == ukuran)
         & (df["fase"] == "ukur"))
    m &= df["partisi"].isna() if partisi is None else (df["partisi"] == partisi)
    return int(m.sum()) >= reps


def hapus_baris(path: Path, cocok):
    """Buang baris CSV yang memenuhi cocok(baris); isi baris lain tidak diubah."""
    if not path.exists():
        return 0
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        kolom, semua = r.fieldnames, list(r)
    sisa = [b for b in semua if not cocok(b)]
    if len(sisa) < len(semua):
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=kolom)
            w.writeheader()
            w.writerows(sisa)
        tmp.replace(path)
    return len(semua) - len(sisa)


def catat_lingkungan():
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        cpu = platform.processor()
    versi = {}
    for nama in ("pandas", "numpy", "sklearn", "dask", "distributed", "joblib", "psutil", "threadpoolctl"):
        try:
            versi[nama] = __import__(nama).__version__
        except Exception:
            versi[nama] = None
    frek = psutil.cpu_freq()
    info = {
        "waktu_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cpu": cpu,
        "core_fisik": psutil.cpu_count(logical=False),
        "core_logis": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 2 ** 30, 2),
        "frekuensi_cpu_mhz": round(frek.current, 1) if frek else None,
        "os": platform.platform(),
        "python": platform.python_version(),
        "gil_aktif": getattr(sys, "_is_gil_enabled", lambda: True)(),
        "pustaka": versi,
        "thread_blas": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "catatan_manual": "Isi sendiri di README: mode daya laptop, status charger, ada/tidaknya thermal throttling.",
    }
    LINGK.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


# ----------------------------------------------------------------------------
def sekarang() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def jalankan_skenario(pend, p, part, todo, reps):
    """Dijalankan di proses terpisah: warm-up + (ukuran x run terukur)."""
    ref = muat_referensi()
    t0 = time.perf_counter()
    muat_model.cache_clear()
    muat_model()
    tulis_baris(COLD, KOLOM_COLD, {"waktu_utc": sekarang(), "komponen": "muat_model", "pendekatan": pend,
                                   "p": p, "waktu_detik": round(time.perf_counter() - t0, 4)})
    cluster = client = None
    if pend == "dask-distributed":
        t0 = time.perf_counter()
        cluster, client = paralel.buat_cluster(p)
        tulis_baris(COLD, KOLOM_COLD, {"waktu_utc": sekarang(), "komponen": "startup_klaster_dask",
                                       "pendekatan": pend, "p": p,
                                       "waktu_detik": round(time.perf_counter() - t0, 4)})
    try:
        t0 = time.perf_counter()  # warm-up pada data kecil, dicatat terpisah
        jalankan_satu(pend, 685, p, part, client)
        tulis_baris(HASIL, KOLOM_HASIL, {
            "waktu_utc": sekarang(), "pendekatan": pend, "p": p, "partisi": part or "", "ukuran": 685,
            "fase": "warmup", "run": 0, "waktu_detik": round(time.perf_counter() - t0, 6),
            "peak_ram_mb": "", "ram_awal_mb": "", "identik": ""})

        for u in todo:
            for r in range(1, reps + 1):
                gc.collect()
                ram_awal = rss_pohon()
                with PemantauRAM() as mon:
                    t0 = time.perf_counter()
                    hasil = jalankan_satu(pend, u, p, part, client)
                    dt = time.perf_counter() - t0
                identik = ""
                if r == 1:  # pemeriksaan kebenaran, di luar waktu ukur
                    if str(u) not in ref:
                        ref[str(u)] = sidik(hasil if pend == "pandas" else jalankan_sekuensial(u))
                        simpan_referensi(ref)
                    identik = sidik(hasil) == ref[str(u)]
                    if identik is False:
                        print(f"  !!! HASIL BERBEDA dari sekuensial (ukuran={u})", flush=True)
                del hasil
                tulis_baris(HASIL, KOLOM_HASIL, {
                    "waktu_utc": sekarang(), "pendekatan": pend, "p": p, "partisi": part or "",
                    "ukuran": u, "fase": "ukur", "run": r, "waktu_detik": round(dt, 6),
                    "peak_ram_mb": round(mon.puncak / MB, 1), "ram_awal_mb": round(ram_awal / MB, 1),
                    "identik": identik})
                print(f"  ukuran={u:>7}  run {r}: {dt:8.3f} s  peakRAM={mon.puncak / MB:7.1f} MB"
                      + (f"  identik={identik}" if identik != "" else ""), flush=True)
    finally:
        if client is not None:
            client.close()
            cluster.close()


def main():
    ap = argparse.ArgumentParser(description="Harness pengukuran Topik B")
    ap.add_argument("--profil", choices=["uji", "penuh"], default="penuh",
                    help="uji = cepat (cek alat ukur), penuh = seluruh eksperimen")
    ap.add_argument("--ukuran", type=int, nargs="+", default=None, choices=UKURAN_VALID)
    ap.add_argument("--pendekatan", nargs="+", default=None,
                    help="batasi pendekatan, mis. pandas joblib")
    ap.add_argument("--ulangan", type=int, default=None, help="jumlah run terukur (default: 5; uji: 2)")
    ap.add_argument("--lanjut", action="store_true", help="lewati skenario yang sudah selesai")
    ap.add_argument("--ulang", nargs="+", default=[], metavar="PENDEKATAN",
                    help="ukur ulang pendekatan ini dari awal (log lama disalin ke results/arsip/)")
    ap.add_argument("--satu", nargs=3, metavar=("PENDEKATAN", "P", "PARTISI"),
                    help="(internal) jalankan satu skenario di proses ini")
    a = ap.parse_args()

    ukuran_list = a.ukuran or ([685, 10_000] if a.profil == "uji" else list(UKURAN_VALID))
    reps = a.ulangan or (2 if a.profil == "uji" else 5)
    if a.profil == "penuh" and reps < 5:
        sys.exit("TOR mewajibkan minimal 5 run per skenario.")

    if a.satu:  # mode worker (proses baru per skenario)
        pend, p, part = a.satu[0], int(a.satu[1]), int(a.satu[2]) or None
        jalankan_skenario(pend, p, part, ukuran_list, reps)
        return

    HASIL.parent.mkdir(parents=True, exist_ok=True)
    info = catat_lingkungan()
    print(f"CPU: {info['cpu']} | core {info['core_fisik']}F/{info['core_logis']}L | RAM {info['ram_gb']} GB")
    print(f"Python {info['python']} (GIL aktif={info['gil_aktif']}) | ukuran={ukuran_list} | run/skenario={reps}")

    if a.ulang:
        arsip = ROOT / "results" / "arsip"
        arsip.mkdir(exist_ok=True)
        cap = datetime.now().strftime("%Y%m%d_%H%M%S")
        for f in (HASIL, COLD):
            if f.exists():
                shutil.copy2(f, arsip / f"{f.stem}_{cap}.csv")
            n = hapus_baris(f, lambda b: b["pendekatan"] in a.ulang)
            print(f"{f.name}: {n} baris lama {a.ulang} dipindah ke arsip")

    skenario = daftar_skenario(a.profil)
    if a.pendekatan:
        skenario = [s for s in skenario if s[0] in a.pendekatan]
    for pend, p, part in skenario:
        todo = [u for u in ukuran_list if not (a.lanjut and sudah_selesai(pend, p, part, u, reps))]
        if not todo:
            continue
        if a.lanjut:  # buang run yang terputus di tengah agar tidak tercampur
            hapus_baris(HASIL, lambda b: (b["pendekatan"], b["p"], b["partisi"], b["fase"])
                        == (pend, str(p), str(part or ""), "ukur") and int(b["ukuran"]) in todo)
        print(f"\n=== {pend} p={p}" + (f" partisi={part}" if part else "") + " ===", flush=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--profil", a.profil,
               "--satu", pend, str(p), str(part or 0), "--ukuran", *map(str, todo), "--ulangan", str(reps)]
        hasil = subprocess.run(cmd)
        if hasil.returncode != 0:
            print(f"  !!! skenario gagal (kode {hasil.returncode}); lanjut ke berikutnya", flush=True)
    print("\nSELESAI. Hasil mentah:", HASIL)


if __name__ == "__main__":
    main()

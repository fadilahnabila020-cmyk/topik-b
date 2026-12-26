"""Uji Iso-Core di klaster laptop: 3 proses di 1 laptop vs 3 proses di 3 laptop.

    uv run python bench/iso_core.py <IP-scheduler>

TOR menyebut 4 vs 4 mesin; klaster ini punya 3 laptop, jadi dipakai 3 vs 3 (1 proses per laptop).
Selain itu setiap laptop diuji sendirian (1 proses), untuk memisahkan pengaruh jaringan dari
perbedaan kecepatan antar-laptop. Urutan konfigurasi digilir tiap run.
Keluaran: results/iso_core_mentah.csv, results/tabel_iso_core.csv, results/klaster_info.json
"""
import csv
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import psutil
from dask.distributed import Client

from src import paralel
from src.pipeline import agregasi, path_data, proses_chunk, urutkan

R = ROOT / "results"
PARTISI = 8


def info_node():
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    return {"host": platform.node(), "cpu": cpu, "core_logis_wsl": psutil.cpu_count(),
            "ram_gb_wsl": round(psutil.virtual_memory().total / 2 ** 30, 2), "os": platform.platform(),
            "python": platform.python_version()}


def frekuensi():
    f = [float(l.split(":")[1]) for l in open("/proc/cpuinfo") if l.startswith("cpu MHz")]
    return round(sum(f) / len(f), 1) if f else None


def sidik_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jalankan(client, u, worker):
    lazy = paralel.buat_ddf(u, PARTISI).map_partitions(proses_chunk, meta=paralel._meta())
    df = lazy.compute(scheduler=client, workers=worker, allow_other_workers=False)
    baris = urutkan(df.reset_index(drop=True))
    return baris, agregasi(baris)


def sidik(hasil):
    return {n: str(int(pd.util.hash_pandas_object(x, index=i).sum()) % 2 ** 64)
            for n, x, i in (("baris", hasil[0], False), ("agregat", hasil[1], True))}


def main():
    client = Client(f"tcp://{sys.argv[1]}:8786", timeout="15s")
    client.get_versions(check=True)
    laptop = {}
    for alamat, w in client.scheduler_info(n_workers=-1)["workers"].items():
        laptop.setdefault(str(w["name"]).rsplit("-", 1)[0] if str(w["name"])[-1].isdigit() else str(w["name"]),
                          []).append(alamat)
    print("Worker:", {k: len(v) for k, v in laptop.items()})
    utama = [k for k, v in laptop.items() if len(v) >= 3]
    if len(laptop) != 3 or len(utama) != 1:
        sys.exit("Butuh 3 laptop: laptop utama 3 worker, dua lainnya masing-masing 1 worker.")
    utama = utama[0]
    lain = [k for k in laptop if k != utama]

    ukuran = [int(x) for x in os.environ.get("UKURAN", "10000,100000,500000").split(",")]
    satu = [v[0] for v in laptop.values()]
    for u in {685, *ukuran}:
        h = client.run(sidik_file, str(path_data(u)), workers=satu)
        if len(set(h.values())) != 1:
            sys.exit(f"Data {u} baris TIDAK sama di semua laptop.")
    print("Data dan versi pustaka sama di ketiga laptop.")
    (R / "klaster_info.json").write_text(json.dumps(
        {k: {"ip": v[0].split("//")[1].split(":")[0], **client.run(info_node, workers=[v[0]])[v[0]]}
         for k, v in laptop.items()}, indent=2))

    ref = json.loads((R / "referensi_hash.json").read_text())
    konfig = {"3 proses di 1 laptop": laptop[utama][:3],
              "3 proses di 3 laptop": [laptop[utama][0]] + [laptop[k][0] for k in lain]}
    solo = {f"1 proses di {k}": [laptop[k][0]] for k in [utama] + lain}
    for w in (*konfig.values(), *solo.values()):  # warm-up, tidak dicatat
        jalankan(client, 685, w)

    rencana = [(u, konfig) for u in ukuran] + [(100_000 if 100_000 in ukuran else ukuran[0], solo)]
    log = []
    for u, kumpulan in rencana:
        nama = list(kumpulan)
        for r in range(1, 6):
            geser = (r - 1) % len(nama)
            for k in nama[geser:] + nama[:geser]:
                t0 = time.perf_counter()
                hasil = jalankan(client, u, kumpulan[k])
                dt = time.perf_counter() - t0
                ok = sidik(hasil) == ref[str(u)]
                fr = client.run(frekuensi, workers=satu)
                log.append({"waktu_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "konfigurasi": k,
                            "ukuran": u, "run": r, "waktu_detik": round(dt, 6), "identik": ok,
                            **{f"mhz_{n}": fr[v[0]] for n, v in laptop.items()}})
                print(f"  {u:>7} baris | {k:<22} | run {r}: {dt:8.3f} s  identik={ok}", flush=True)
                with open(R / "iso_core_mentah.csv", "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=log[0].keys())
                    w.writeheader()
                    w.writerows(log)
    d = pd.DataFrame(log)
    t = d.groupby(["ukuran", "konfigurasi"], sort=False)["waktu_detik"].agg(["median", "mean", "std", "size"]).reset_index()
    t.round(4).to_csv(R / "tabel_iso_core.csv", index=False)
    print("\n" + t.round(3).to_string(index=False) + "\n\nSELESAI")
    client.close()


if __name__ == "__main__":
    main()

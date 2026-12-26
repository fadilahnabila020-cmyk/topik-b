"""Buat semua tabel dan grafik Topik B dari results/hasil_mentah.csv.

    uv run python results/buat_grafik.py

Keluaran di results/: tabel_ringkasan.csv, tabel_scaling.csv, tabel_titik_impas.csv,
dan folder grafik/ (PNG 300 dpi). Tidak ada angka yang diketik manual.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

R = Path(__file__).resolve().parent
G = R / "grafik"
G.mkdir(exist_ok=True)
URUT = ["pandas", "joblib", "dask-threads", "dask-processes", "dask-distributed"]
NAMA = {"pandas": "Pandas", "joblib": "joblib", "dask-threads": "Dask threads",
        "dask-processes": "Dask processes", "dask-distributed": "Dask distributed"}
WARNA = dict(zip(URUT, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
TANDA = dict(zip(URUT, "osD^v"))
PARALEL = URUT[1:]
PS = [1, 2, 4, 8]
P_GRAFIK = 8  # p yang dipakai pada grafik waktu & RAM

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .6,
                     "axes.axisbelow": True, "axes.edgecolor": "#999999", "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def ribuan(x, _=None):
    return f"{int(x):,}".replace(",", ".")


def desimal(x, _=None):
    return f"{x:g}".replace(".", ",")


def simpan(fig, nama):
    fig.savefig(G / nama)
    plt.close(fig)


raw = pd.read_csv(R / "hasil_mentah.csv")
d = raw[raw["fase"] == "ukur"].copy()
d["partisi"] = d["partisi"].fillna(0).astype(int)
if not (d["identik"].dropna().astype(str) == "True").all():
    raise SystemExit("Ada hasil yang TIDAK identik dengan versi sekuensial.")
kunci = ["pendekatan", "p", "partisi", "ukuran"]
ring = d.groupby(kunci).agg(
    n_run=("run", "size"), median_s=("waktu_detik", "median"), rata_s=("waktu_detik", "mean"),
    std_s=("waktu_detik", "std"), peak_ram_mb=("peak_ram_mb", "median")).reset_index()
kurang = ring[ring["n_run"] < 5]
if len(kurang):
    print("PERINGATAN: skenario dengan < 5 run:\n", kurang[kunci + ["n_run"]].to_string(index=False))
ring.round(4).to_csv(R / "tabel_ringkasan.csv", index=False)
UK = sorted(ring["ukuran"].unique())


def med(pend, p, part, u, kol="median_s"):
    m = ring[(ring.pendekatan == pend) & (ring.p == p) & (ring.partisi == part) & (ring.ukuran == u)]
    return float(m[kol].iloc[0]) if len(m) else np.nan


# --- speedup, efisiensi, Karp-Flatt, Amdahl ---------------------------------
baris = []
for u in UK:
    t_seq = med("pandas", 1, 0, u)
    for pend in PARALEL:
        t1 = med(pend, 1, 8, u)
        s2 = t1 / med(pend, 2, 8, u)
        f = min(max((1 / s2 - 1 / 2) / (1 - 1 / 2), 0), 1)  # fraksi serial dari p=2
        for p in PS:
            tp = med(pend, p, 8, u)
            sa, sr = t_seq / tp, t1 / tp
            kf = lambda s: np.nan if p == 1 else (1 / s - 1 / p) / (1 - 1 / p)
            baris.append(dict(ukuran=u, pendekatan=pend, p=p, median_s=tp, S_absolut=sa, E_absolut=sa / p,
                              S_relatif=sr, E_relatif=sr / p, karp_flatt_relatif=kf(sr),
                              karp_flatt_absolut=kf(sa), S_amdahl_dari_p2=1 / (f + (1 - f) / p)))
sc = pd.DataFrame(baris)
sc.round(4).to_csv(R / "tabel_scaling.csv", index=False)

# --- titik impas terhadap Pandas (interpolasi log-log antar ukuran terukur) --
imp = []
for pend in PARALEL:
    for p in PS:
        r = np.array([np.log(med(pend, p, 8, u) / med("pandas", 1, 0, u)) for u in UK])
        if (r < 0).all():
            ket, n = f"lebih cepat di semua ukuran (<= {UK[0]})", np.nan
        elif r[-1] >= 0:
            ket, n = "tidak mengungguli Pandas pada ukuran terbesar", np.nan
        else:
            i = max(k for k in range(len(UK)) if r[k] >= 0)
            t = r[i] / (r[i] - r[i + 1])
            n = np.exp(np.log(UK[i]) + t * (np.log(UK[i + 1]) - np.log(UK[i])))
            ket = f"antara {UK[i]} dan {UK[i + 1]} baris"
        imp.append(dict(pendekatan=pend, p=p, titik_impas_baris=round(n) if n == n else "", keterangan=ket))
imp = pd.DataFrame(imp)
imp.to_csv(R / "tabel_titik_impas.csv", index=False)

# --- Grafik 1: waktu vs ukuran ----------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 4))
for pend in URUT:
    p, part = (1, 0) if pend == "pandas" else (P_GRAFIK, 8)
    ax.plot(UK, [med(pend, p, part, u) for u in UK], color=WARNA[pend], marker=TANDA[pend], lw=2, ms=6,
            label=NAMA[pend] + ("" if pend == "pandas" else f" (p={p})"))
ada, teks = False, []
for _, b in imp[(imp.p == P_GRAFIK) & (imp.titik_impas_baris != "")].iterrows():
    n = float(b.titik_impas_baris)
    y = np.exp(np.interp(np.log(n), np.log(UK), np.log([med("pandas", 1, 0, u) for u in UK])))
    ax.plot(n, y, "o", ms=13, mfc="none", mec="#191919", mew=1.4, zorder=5, label=None if ada else "Titik impas")
    teks.append(f"{NAMA[b.pendekatan]}: ±{ribuan(round(n, -2))} baris")
    ada = True
if teks:
    ax.text(.99, .03, "Titik impas terhadap Pandas\n" + "\n".join(teks), transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8)
ax.set(xscale="log", yscale="log", xlabel="Ukuran data (baris)", ylabel="Waktu median (detik)")
ax.set_xticks(UK); ax.xaxis.set_major_formatter(FuncFormatter(ribuan)); ax.minorticks_off()
ax.yaxis.set_major_formatter(FuncFormatter(desimal)); ax.legend(fontsize=8, loc="upper left")
simpan(fig, "1_waktu_vs_ukuran.png")

# --- Grafik 2: peak RAM ------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 3.6))
w = .16
for i, pend in enumerate(URUT):
    p, part = (1, 0) if pend == "pandas" else (P_GRAFIK, 8)
    y = [med(pend, p, part, u, "peak_ram_mb") for u in UK]
    x = np.arange(len(UK)) + (i - 2) * w
    ax.bar(x, y, w * .9, color=WARNA[pend], label=NAMA[pend] + ("" if pend == "pandas" else f" (p={p})"))
    ax.text(x[-1], y[-1] + 40, ribuan(round(y[-1])), ha="center", fontsize=7)
ax.set_xticks(range(len(UK)), [ribuan(u) for u in UK])
ax.set(xlabel="Ukuran data (baris)", ylabel="Peak RAM median (MB)")
ax.yaxis.set_major_formatter(FuncFormatter(ribuan)); ax.grid(axis="x", visible=False)
ax.legend(fontsize=8, loc="upper left", ncol=2); ax.set_ylim(top=ax.get_ylim()[1] * 1.22)
simpan(fig, "2_peak_ram.png")

# --- Grafik 3: pengaruh jumlah partisi (p=4) ---------------------------------
fig, axs = plt.subplots(1, len(UK), figsize=(7.2, 2.6))
for ax, u in zip(axs, UK):
    for pend in ("dask-threads", "dask-distributed"):
        ax.plot(range(3), [med(pend, 4, k, u) for k in (2, 8, 32)], color=WARNA[pend], marker=TANDA[pend],
                lw=2, ms=6, label=f"{NAMA[pend]} (p=4)")
    ax.axhline(med("pandas", 1, 0, u), color="#666666", ls="--", lw=1.2, label="Pandas (acuan)")
    ax.set_xticks(range(3), ["2", "8", "32"]); ax.set_ylim(0, ax.get_ylim()[1] * 1.08); ax.set_xlim(-.3, 2.3)
    ax.set_title(f"{ribuan(u)} baris", fontsize=9); ax.set_xlabel("Jumlah partisi")
    ax.yaxis.set_major_formatter(FuncFormatter(desimal))
axs[0].set_ylabel("Waktu median (detik)")
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, .95))
simpan(fig, "3_pengaruh_partisi.png")

# --- Grafik 4: S(p), E(p), Karp-Flatt pada ukuran terbesar -------------------
u = UK[-1]
fig, axs = plt.subplots(1, 3, figsize=(7.4, 3))
for pend in PARALEL:
    s = sc[(sc.ukuran == u) & (sc.pendekatan == pend)]
    gaya = dict(color=WARNA[pend], marker=TANDA[pend], lw=2, ms=6, label=NAMA[pend])
    axs[0].plot(s.p, s.S_absolut, **gaya); axs[1].plot(s.p, s.E_absolut, **gaya)
    axs[2].plot(s.p[1:], s.karp_flatt_relatif[1:], **gaya)
axs[0].plot(PS, PS, "--", color="#666666", lw=1.2, label="Ideal"); axs[1].axhline(1, ls="--", color="#666666", lw=1.2)
for ax, j, yl in zip(axs, ("Speedup absolut", "Efisiensi absolut", "Karp–Flatt (relatif)"), ("S(p)", "E(p)", "e")):
    ax.set_title(j, fontsize=9); ax.set_xlabel("Jumlah worker (p)"); ax.set_ylabel(yl); ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(FuncFormatter(desimal))
axs[0].set_xticks(PS); axs[1].set_xticks(PS); axs[2].set_xticks(PS[1:])
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=5, fontsize=8, bbox_to_anchor=(.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, .94))
simpan(fig, "4_speedup_efisiensi_karpflatt.png")

# --- Grafik 5: terukur vs prediksi Amdahl ------------------------------------
fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.5), sharey=True)
for ax, pend in zip(axs, PARALEL):
    s = sc[(sc.ukuran == u) & (sc.pendekatan == pend)]
    ax.plot(s.p, s.S_relatif, color=WARNA[pend], marker=TANDA[pend], lw=2, ms=6)
    ax.plot(s.p, s.S_amdahl_dari_p2, "--", color="#191919", lw=1.3)
    ax.set_title(NAMA[pend], fontsize=9); ax.set_xticks(PS); ax.set_xlabel("p"); ax.set_ylim(bottom=0)
axs[0].set_ylabel("Speedup relatif")
h = [plt.Line2D([], [], color="#666666", marker="o", lw=2), plt.Line2D([], [], color="#191919", ls="--")]
fig.legend(h, ["Terukur", "Prediksi Amdahl (fraksi serial dari p=2)"], loc="upper center", ncol=2, fontsize=8,
           bbox_to_anchor=(.5, 1.05))
fig.tight_layout(rect=(0, 0, 1, .93))
simpan(fig, "5_amdahl.png")

print(f"Skenario: {len(ring)} | run terukur: {len(d)} | semua identik dengan sekuensial")
print("\nTitik impas terhadap Pandas:\n" + imp.to_string(index=False))
print(f"\nScaling pada {ribuan(u)} baris:\n" + sc[sc.ukuran == u].drop(columns="ukuran").round(3).to_string(index=False))
print("\nTabel dan grafik tersimpan di:", R)

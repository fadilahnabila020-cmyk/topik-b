"""Latih model sentimen klasik (TF-IDF + Logistic Regression) pada SmSA train.

Akurasi dilaporkan HANYA pada split test SmSA asli (TOR Bag. 2, Topik B).
Hasil: results/model_sentimen.joblib dan results/akurasi_sentimen.json
"""
import json
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

from src.pipeline import DATA_DIR, MODEL_PATH, ROOT, bersihkan_teks


def baca_smsa(nama: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / nama, sep="\t", names=["teks", "label"], quoting=3, dtype=str).dropna()
    df["teks"] = df["teks"].map(bersihkan_teks)
    return df


def main():
    train = baca_smsa("smsa_train.tsv")
    test = baca_smsa("smsa_test.tsv")

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("lr", LogisticRegression(max_iter=1000, C=10.0, random_state=2026)),
    ])
    model.fit(train["teks"].tolist(), train["label"].tolist())

    akurasi = accuracy_score(test["label"], model.predict(test["teks"].tolist()))
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    (ROOT / "results" / "akurasi_sentimen.json").write_text(json.dumps({
        "metode": "TF-IDF (1-2 gram) + Logistic Regression",
        "data_latih": "smsa_train.tsv",
        "data_uji": "smsa_test.tsv",
        "n_latih": len(train), "n_uji": len(test),
        "akurasi_test": round(float(akurasi), 4),
    }, indent=2), encoding="utf-8")
    print(f"Latih: {len(train)} baris | Uji: {len(test)} baris | Akurasi test = {akurasi:.4f}")
    print(f"Model disimpan: {MODEL_PATH}")


if __name__ == "__main__":
    main()

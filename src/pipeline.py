import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CSV_DosyaYolu = "data/processed/clean_products.csv"


def hedefi_ayir_ve_temizle(df):
    sizinti = ["target", "rating", "review_count", "quality_score", "price_segment"]
    return df.drop(columns=sizinti, errors="ignore"), df["target"].astype(int)


def ozellik_uret(df, alt_kategori_ort_fiyatlar=None):
    df, isim = df.copy(), df["name"].fillna("")
    df["name_length"] = isim.str.len()
    df["word_count"] = isim.str.split().str.len()
    if alt_kategori_ort_fiyatlar is None:
        alt_kategori_ort_fiyatlar = df.groupby("sub_category")["price"].median().to_dict()
    genel_medyan = float(np.median(list(alt_kategori_ort_fiyatlar.values())))
    df["price_to_subcat_ratio"] = df["price"] / df["sub_category"].map(alt_kategori_ort_fiyatlar).fillna(genel_medyan)
    return df, alt_kategori_ort_fiyatlar


def on_isleyici_kur():
    return ColumnTransformer([
        ("num", StandardScaler(), ["price", "name_length", "word_count", "price_to_subcat_ratio"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["category", "sub_category"]),
        ("tfidf", TfidfVectorizer(max_features=1500, ngram_range=(1, 2), stop_words="english"), "name"),
    ])


def veriyi_yukle_ve_hazirla(csv_yolu=None):
    X_ham, y = hedefi_ayir_ve_temizle(pd.read_csv(csv_yolu or CSV_DosyaYolu))
    X_eg_ham, X_t_ham, y_eg, y_t = train_test_split(X_ham, y, test_size=0.2, random_state=42, stratify=y)
    X_eg_oz, alt_kategori_ort = ozellik_uret(X_eg_ham)
    X_t_oz, _ = ozellik_uret(X_t_ham, alt_kategori_ort)
    on_isleyici = on_isleyici_kur()
    return on_isleyici.fit_transform(X_eg_oz), on_isleyici.transform(X_t_oz), y_eg, y_t, on_isleyici, alt_kategori_ort
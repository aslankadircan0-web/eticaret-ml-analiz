import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CSV_DosyaYolu= "data/processed/clean_products.csv"


def hedefi_ayir_ve_temizle(df):
    df = df.copy()  
    y = df["target"].astype(int)
    sizinti_sutunlari = ["target", "rating", "review_count", "quality_score", "price_segment"]
    
    silinecek_sutunlar = []
    for sutun in sizinti_sutunlari:
        if sutun in df.columns:
            silinecek_sutunlar.append(sutun)

    X = df.drop(columns=silinecek_sutunlar)

    return X, y


def ozellik_uret(df, alt_kategori_ort_fiyatlar=None):
    df = df.copy()

    # 1. Metin uzunluk özellikleri
    df["name_length"] = df["name"].fillna("").str.len()
    df["word_count"] = df["name"].fillna("").str.split().str.len()

    # 2. Ürünün kendi alt kategorisindeki ortalama fiyata oranı
    if alt_kategori_ort_fiyatlar is None:
        alt_kategori_ort_fiyatlar = df.groupby("sub_category")["price"].mean().to_dict()
        
    genel_ortalama = float(np.mean(list(alt_kategori_ort_fiyatlar.values())))
    beklenen_fiyat = df["sub_category"].map(alt_kategori_ort_fiyatlar).fillna(genel_ortalama)
    df["price_to_subcat_ratio"] = df["price"] / beklenen_fiyat

    return df, alt_kategori_ort_fiyatlar


def on_isleyici_kur():
    sayisal_sutunlar = ["price", "name_length", "word_count", "price_to_subcat_ratio"]
    kategorik_sutunlar = ["category", "sub_category"]

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), sayisal_sutunlar),
            ("cat", OneHotEncoder(handle_unknown="ignore"), kategorik_sutunlar),
            (
                "tfidf",
                TfidfVectorizer(max_features=1500, ngram_range=(1, 2), stop_words="english"),
                "name",
            ),
        ]
    )


def veriyi_yukle_ve_hazirla(csv_yolu=None):
    if csv_yolu is None:
        csv_yolu = CSV_DosyaYolu
        
    ham_veri = pd.read_csv(csv_yolu)
    X_ham, y = hedefi_ayir_ve_temizle(ham_veri)

    X_egitim_ham, X_test_ham, y_egitim, y_test = train_test_split(
        X_ham, y, test_size=0.2, random_state=42, stratify=y
    )

    X_egitim_ozellikli, alt_kategori_ort = ozellik_uret(X_egitim_ham)
    X_test_ozellikli, _ = ozellik_uret(X_test_ham, alt_kategori_ort)

    on_isleyici = on_isleyici_kur()
    X_egitim_hazir = on_isleyici.fit_transform(X_egitim_ozellikli)
    X_test_hazir = on_isleyici.transform(X_test_ozellikli)

    return (
        X_egitim_hazir,
        X_test_hazir,
        y_egitim,
        y_test,
        on_isleyici,
        alt_kategori_ort,
    )
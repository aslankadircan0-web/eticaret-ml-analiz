import os
import pandas as pd


RAW_PATH =r"data/raw/Amazon-Products.csv"
PROCESSED_PATH = r"data/processed/clean_products.csv"


def clean_currency(series: pd.Series) -> pd.Series:
    """Para birimi sembollerini (₹, $, TL, virgül, boşluk vb.) temizleyip float'a çevirir."""
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace(r"[^\d.]", "", regex=True)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def min_max_normalize(series: pd.Series) -> pd.Series:
    """Verilen seriyi 0-1 aralığına çeker."""
    min_val = series.min()
    max_val = series.max()
    if max_val == min_val:
        return pd.Series(0.0, index=series.index)
    return (series - min_val) / (max_val - min_val)


def run_pipeline(raw_path: str = RAW_PATH, output_path: str = PROCESSED_PATH) -> None:
    # 0. Ham veriyi okuma
    df = pd.read_csv(raw_path)
    print(f"Ham veri boyutu: {df.shape}")

    # CSV'den gelebilecek gereksiz indeks sütununu kaldırma
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # 1. Fiyat sütunundaki sembolleri temizleyip float yapma
    # İndirimli fiyat varsa onu, yoksa normal fiyatı baz alıyoruz
    discount_price = clean_currency(df["discount_price"])
    actual_price = clean_currency(df["actual_price"])
    df["price"] = discount_price.fillna(actual_price)

    # Puan ve yorum sayısındaki kirli metinleri ('Get', 'FREE', 'Only X left' vb.) NaN yapıp sayısala çevirme
    df["rating"] = pd.to_numeric(df["ratings"], errors="coerce")
    df.loc[(df["rating"] < 0) | (df["rating"] > 5), "rating"] = pd.NA

    df["review_count"] = pd.to_numeric(
        df["no_of_ratings"].astype(str).str.replace(",", "", regex=False),
        errors="coerce",
    )

    # 2. Tekrarlı kayıtları silme
    df = df.drop_duplicates().copy()

    # Kategori veya fiyatı tamamen eksik satırları çıkarma
    df = df.dropna(subset=["price", "main_category"]).copy()

    # 3. Eksik değerleri kategori medyanıyla doldurma
    category_rating_median = df.groupby("main_category")["rating"].transform("median")
    df["rating"] = df["rating"].fillna(category_rating_median)
    df["rating"] = df["rating"].fillna(df["rating"].median())

    # Eksik yorum sayılarını 0 ile doldurma (kategori medyanı istersen üstteki gibi transform kullanabilirsin)
    df["review_count"] = df["review_count"].fillna(0).astype(int)

    # 4. Fiyatı 0 veya negatif olanları ve IQR kuralıyla aykırı fiyatları temizleme
    df = df[df["price"] > 0].copy()

    q1 = df["price"].quantile(0.25)
    q3 = df["price"].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    df = df[(df["price"] >= lower_bound) & (df["price"] <= upper_bound)].copy()

    # 5. Binning (Kova Metodu) ile fiyat segmenti oluşturma
    df["price_segment"] = pd.qcut(
        df["price"],
        q=3,
        labels=["Ekonomik", "Orta", "Premium"],
    )

    # 6. Min-Max normalizasyonu ile 0-1 arası ağırlıklı quality_score hesaplama
    norm_rating = min_max_normalize(df["rating"])
    norm_reviews = min_max_normalize(df["review_count"])
    df["quality_score"] = (0.7 * norm_rating + 0.3 * norm_reviews).round(4)

    # Çıktı sütunlarını düzenleme
    output_df = df[
        [
            "name",
            "main_category",
            "sub_category",
            "price",
            "rating",
            "review_count",
            "price_segment",
            "quality_score",
        ]
    ].rename(columns={"main_category": "category"})

    # Çıktı klasörünü oluşturup kaydetme
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    output_df.to_csv(output_path, index=False)

    print(f"Temizlenmiş veri boyutu: {output_df.shape}")
    print(f"IQR sınırları -> Alt: {lower_bound:.2f}, Üst: {upper_bound:.2f}")
    print(f"Dosya kaydedildi: {output_path}")


if __name__ == "__main__":
    run_pipeline()
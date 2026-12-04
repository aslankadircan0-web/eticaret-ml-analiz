import glob
import os
import numpy as np
import pandas as pd

RAW_DATA_DIR = "data/raw"
PROCESSED_DATA_PATH = "data/processed/clean_products.csv"

# Çıktıdaki 'category' sütunu için 'sub_category' veya 'main_category' seçebilirsin
CATEGORY_COL = "sub_category"


def load_all_raw_csvs(raw_dir: str) -> pd.DataFrame:
    """data/raw/ klasöründeki tüm CSV dosyalarını okur ve birleştirir."""
    csv_files = sorted(glob.glob(os.path.join(raw_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"'{raw_dir}' klasöründe hiç CSV dosyası bulunamadı.")

    dfs = []
    skipped_empty = 0

    for filepath in csv_files:
        filename = os.path.basename(filepath)
        # Eğer veri setinin tamamını içeren özet dosya da klasördeyse çift okunmasını önle
        if filename.lower() == "amazon-products.csv" and len(csv_files) > 1:
            continue

        try:
            temp_df = pd.read_csv(filepath)
        except pd.errors.EmptyDataError:
            skipped_empty += 1
            continue

        if temp_df.empty:
            skipped_empty += 1
            continue

        # Olası gereksiz 'Unnamed: 0' sütununu kaldır
        temp_df = temp_df.loc[:, ~temp_df.columns.str.contains(r"^Unnamed")]
        dfs.append(temp_df)

    print(f"Okunan dosya sayısı: {len(dfs)} | Atlanan boş dosya: {skipped_empty}")
    combined_df = pd.concat(dfs, ignore_index=True)
    print(f"Birleştirilmiş ham satır sayısı: {len(combined_df)}")
    return combined_df


def clean_prices_and_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """1) Fiyat sembollerini temizleyip float yapar; puan ve yorum sayısını sayıya çevirir."""
    def parse_price(series: pd.Series) -> pd.Series:
        cleaned = (
            series.astype(str)
            .str.replace(r"[^\d.]", "", regex=True)
            .replace("", np.nan)
        )
        return pd.to_numeric(cleaned, errors="coerce")

    discount_num = parse_price(df["discount_price"])
    actual_num = parse_price(df["actual_price"])

    # İndirimli fiyat varsa onu al, yoksa normal fiyatı kullan
    df["price"] = discount_num.fillna(actual_num)
    # 0 veya negatif hatalı fiyatları NaN yap
    df.loc[df["price"] <= 0, "price"] = np.nan

    # Puanları (ratings) temizle (0-5 dışı ve 'Get', 'FREE' gibi metinler NaN olur)
    df["rating"] = pd.to_numeric(df["ratings"], errors="coerce")
    df.loc[(df["rating"] < 0) | (df["rating"] > 5), "rating"] = np.nan

    # Yorum sayısını (no_of_ratings) temizle (virgülleri sil, metinleri NaN yap)
    df["review_count"] = pd.to_numeric(
        df["no_of_ratings"].astype(str).str.replace(",", "", regex=False),
        errors="coerce",
    )
    df.loc[df["review_count"] < 0, "review_count"] = np.nan

    # Kategori ve ürün adı temizliği
    df["name"] = df["name"].astype(str).str.strip()
    df["category"] = df[CATEGORY_COL].astype(str).str.strip()

    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """2) Amazon ASIN ve ürün adı bazlı tekrarlı kayıtları siler."""
    before = len(df)

    if "link" in df.columns:
        df["asin"] = df["link"].astype(str).str.extract(r"/dp/([A-Z0-9]{10})")
        has_asin = df["asin"].notna()
        df_with_asin = df[has_asin].drop_duplicates(subset=["asin"], keep="first")
        df_without_asin = df[~has_asin]
        df = pd.concat([df_with_asin, df_without_asin], ignore_index=True)

    # Aynı kategori içinde birebir aynı isme sahip tekrarları da temizle
    df = df.drop_duplicates(subset=["name", "category"], keep="first").copy()
    print(f"Tekrarlı kayıtlar silindi: {before} -> {len(df)}")
    return df


def fill_missing_with_category_median(df: pd.DataFrame) -> pd.DataFrame:
    """3) Eksik sayısal değerleri kategori medyanıyla doldurur."""
    df = df.dropna(subset=["name", "category"]).copy()

    for col in ["price", "rating", "review_count"]:
        cat_medians = df.groupby("category")[col].transform("median")
        df[col] = df[col].fillna(cat_medians)
        # Eğer bir kategorinin tüm satırları boşsa genel medyan ile doldur
        df[col] = df[col].fillna(df[col].median())

    df["price"] = df["price"].round(2)
    df["rating"] = df["rating"].round(2)
    df["review_count"] = df["review_count"].round().astype(int)
    return df


def remove_price_outliers_iqr(df: pd.DataFrame) -> pd.DataFrame:
    """4) Kategori bazlı IQR kuralıyla aykırı fiyatları temizler."""
    before = len(df)

    q1 = df.groupby("category")["price"].transform(lambda s: s.quantile(0.25))
    q3 = df.groupby("category")["price"].transform(lambda s: s.quantile(0.75))
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    df = df[(df["price"] >= lower_bound) & (df["price"] <= upper_bound)].copy()
    print(f"IQR aykırı değer temizliği: {before} -> {len(df)}")
    return df


def create_price_segments(df: pd.DataFrame) -> pd.DataFrame:
    """5) Binning (Kova Metodu) ile 'Ekonomik', 'Orta', 'Premium' segmenti oluşturur."""
    df["segment"] = pd.qcut(
        df["price"],
        q=3,
        labels=["Ekonomik", "Orta", "Premium"],
        duplicates="drop",
    )
    return df


def calculate_quality_score(df: pd.DataFrame) -> pd.DataFrame:
    """6) Min-Max normalizasyonu ile 0-1 arası 'quality_score' hesaplar."""
    def min_max_scale(series: pd.Series) -> pd.Series:
        min_val = series.min()
        max_val = series.max()
        if max_val == min_val:
            return pd.Series(0.0, index=series.index)
        return (series - min_val) / (max_val - min_val)

    norm_rating = min_max_scale(df["rating"])
    norm_reviews = min_max_scale(df["review_count"])

    # %70 puan + %30 yorum sayısı (sonuç kesin olarak 0-1 aralığında olur)
    df["quality_score"] = (0.7 * norm_rating + 0.3 * norm_reviews).round(4)
    return df


def run_pipeline() -> None:
    df = load_all_raw_csvs(RAW_DATA_DIR)
    df = clean_prices_and_metrics(df)
    df = remove_duplicates(df)
    df = fill_missing_with_category_median(df)
    df = remove_price_outliers_iqr(df)
    df = create_price_segments(df)
    df = calculate_quality_score(df)

    # Sıralı ve benzersiz product_id oluştur
    df = df.reset_index(drop=True)
    df["product_id"] = df.index + 1

    # İstenen kesin sütun sırası ve isimleri
    final_columns = [
        "product_id",
        "name",
        "category",
        "price",
        "rating",
        "review_count",
        "segment",
        "quality_score",
    ]
    clean_df = df[final_columns]

    os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
    clean_df.to_csv(PROCESSED_DATA_PATH, index=False, encoding="utf-8")

    print("-" * 50)
    print(f"Kurulum tamamlandı! Kaydedilen dosya: {PROCESSED_DATA_PATH}")
    print(f"Toplam temiz ürün sayısı: {len(clean_df)}")
    print("Eksik değer kontrolü:\n", clean_df.isna().sum())
    print("\nSegment dağılımı:\n", clean_df["segment"].value_counts())


if __name__ == "__main__":
    run_pipeline()
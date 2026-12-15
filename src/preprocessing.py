import os
import pandas as pd

# Dosya yolları ve temel ayarlar
ham_dosya = "data/raw/Amazon-Products.csv"
cikti_dosya = "data/processed/clean_products.csv"

hedef_min_puan = 4.0
hedef_min_yorum = 20
iqr_carpan = 3.0  # 1.5 standart, 3.0 pahalı ürünleri daha esnek korur


def fiyat_temizle(sutun):
    temiz = sutun.astype(str).str.replace(",", "", regex=False)
    temiz = temiz.str.replace(r"[^\d.]", "", regex=True)
    return pd.to_numeric(temiz, errors="coerce")


# 1. Ham veriyi okuma ve gereksiz sütunları düşürme
df = pd.read_csv(ham_dosya)
ilk_satir = len(df)
df = df.drop(columns=["Unnamed: 0", "discount_price"], errors="ignore")

# 2. Temel sütunları temizleme (ad, fiyat, puan, yorum)
df["name"] = df["name"].astype(str).str.strip()
df.loc[df["name"].isin(["", "nan", "None"]), "name"] = pd.NA

df["price"] = fiyat_temizle(df["actual_price"])

df["rating"] = pd.to_numeric(df["ratings"], errors="coerce")
df.loc[(df["rating"] < 0) | (df["rating"] > 5), "rating"] = pd.NA

df["review_count"] = pd.to_numeric(
    df["no_of_ratings"].astype(str).str.replace(",", "", regex=False),
    errors="coerce"
)

# 3. Eksik, tekrarlı ve hatalı fiyatlı satırları silme
df = df.dropna(subset=["name", "price", "main_category", "sub_category"])
df = df.sort_values("review_count", ascending=False).drop_duplicates(
    subset=["name", "main_category", "sub_category", "price"]
)
df = df[df["price"] > 0].copy()

# 4. Alt kategori bazlı tek kademeli IQR aykırı değer temizliği
q1 = df.groupby("sub_category")["price"].quantile(0.25)
q3 = df.groupby("sub_category")["price"].quantile(0.75)
iqr = q3 - q1

alt_sinir = df["sub_category"].map(q1 - iqr_carpan * iqr)
ust_sinir = df["sub_category"].map(q3 + iqr_carpan * iqr)
df = df[(df["price"] >= alt_sinir) & (df["price"] <= ust_sinir)].copy()

# 5. Eksik yorum/puanları 0 yapma ve target oluşturma
df["review_count"] = df["review_count"].fillna(0).astype(int)
df["rating"] = df["rating"].fillna(0.0)

df["target"] = (
    (df["rating"] >= hedef_min_puan) & (df["review_count"] >= hedef_min_yorum)
).astype(int)

# 6. Alt kategori içi fiyat segmenti
df["price_segment"] = df.groupby("sub_category")["price"].transform(
    lambda x: pd.cut(x, bins=3, labels=["Ekonomik", "Orta", "Premium"]).astype(str)
)

# 7. Sütunları düzenleyip kaydetme
son_df = df[[
    "name",
    "main_category",
    "sub_category",
    "price",
    "rating",
    "review_count",
    "price_segment",
    "target"
]].rename(columns={"main_category": "category"})

os.makedirs("data/processed", exist_ok=True)
son_df.to_csv(cikti_dosya, index=False)

# 8. Özet rapor
basarili = int((son_df["target"] == 1).sum())
print(f"Ham satır: {ilk_satir} -> Temiz satır: {len(son_df)}")
print(f"Target 1 (Başarılı): {basarili} (%{basarili / len(son_df) * 100:.2f})")
print(f"Kaydedildi: {cikti_dosya}")
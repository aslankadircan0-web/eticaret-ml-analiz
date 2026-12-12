import os
import pandas as pd
import numpy as np

# dosya yolları
ham_dosya = "data/raw/Amazon-Products.csv"
cikti_dosya = "data/processed/clean_products.csv"

# --- OYNANACAK AYARLAR ---
# target (başarılı/riskli) oranını değiştirmek için bu ikisiyle oyna
hedef_min_puan = 4     # örn: 4.0 yaparsan Target 1 oranı artar
hedef_min_yorum = 20    # sabit sayı yerine medyan kullanmak istersen None yaz

# quality_score ağırlıkları (ikisinin toplamı 1.0 olmalı)
puan_agirligi = 0.5
yorum_agirligi = 0.5

# iki kademeli alt kategori IQR çarpanları
iqr_normal_carpan = 1.5   # yorumsuz ürünler bu sınırın dışındaysa silinir
iqr_ekstrem_carpan = 3.0  # yorumlu ürünler en fazla bu sınıra kadar korunur
# -------------------------


# fiyattaki rupi, dolar, virgül vs. temizleyip float yapma fonksiyonu
def fiyat_temizle(sutun):
    temiz = sutun.astype(str).str.replace(",", "", regex=False)
    temiz = temiz.str.replace(r"[^\d.]", "", regex=True)
    return pd.to_numeric(temiz, errors="coerce")

# 0-1 arası min-max normalizasyon
def minmax_normalizasyon(sutun):
    en_kucuk = sutun.min()
    en_buyuk = sutun.max()
    if en_buyuk == en_kucuk:
        return pd.Series(0.0, index=sutun.index)
    return (sutun - en_kucuk) / (en_buyuk - en_kucuk)


# 1. Ham veriyi okuma
df = pd.read_csv(ham_dosya)
ilk_satir_sayisi = len(df)

# bazen csv'den gereksiz Unnamed: 0 sütunu geliyor, varsa siliyoruz
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

# 2. name sütununu ham veriden alıp başındaki sonundaki boşlukları temizleme
df["name"] = df["name"].astype(str).str.strip()
df.loc[df["name"].isin(["", "nan", "None"]), "name"] = pd.NA

# fiyat sütunlarını temizleme (indirimli fiyat yoksa normal fiyatı alıyoruz)
indirimli = fiyat_temizle(df["discount_price"])
normal = fiyat_temizle(df["actual_price"])
df["price"] = indirimli.fillna(normal)

# puan ve yorum sayısındaki bozuk metinleri ('Get', 'FREE' vs.) NaN yapıp sayısala çevirme
df["rating"] = pd.to_numeric(df["ratings"], errors="coerce")
df.loc[(df["rating"] < 0) | (df["rating"] > 5), "rating"] = pd.NA

df["review_count"] = pd.to_numeric(
    df["no_of_ratings"].astype(str).str.replace(",", "", regex=False),
    errors="coerce"
)

# 3. Eksik ve tekrarlı satırları silme
onceki = len(df)
df = df.dropna(subset=["name", "price", "main_category", "sub_category"]).copy()
silinen_eksik = onceki - len(df)

onceki = len(df)
df = (
    df.sort_values("review_count", ascending=False)
    .drop_duplicates(subset=["name", "main_category", "sub_category", "price"])
    .copy()
)
silinen_tekrar = onceki - len(df)

# sadece tüm sütunları birebir aynı olan tam tekrarları siliyoruz (farklı link/alt kategoriler kalır)
onceki = len(df)
df = df.drop_duplicates().copy()
silinen_tekrar = onceki - len(df)

# fiyatı 0 veya negatif olan hatalı ürünleri silme
onceki = len(df)
df = df[df["price"] > 0].copy()
silinen_sifir_fiyat = onceki - len(df)

# 4. İki kademeli alt kategori bazlı IQR (1.5x ve 3.0x)
alt_kat_q1 = df.groupby("sub_category")["price"].quantile(0.25)
alt_kat_q3 = df.groupby("sub_category")["price"].quantile(0.75)
alt_kat_iqr = alt_kat_q3 - alt_kat_q1

# 1.5x IQR sınırları
alt_sinir_1_5 = alt_kat_q1 - iqr_normal_carpan * alt_kat_iqr
ust_sinir_1_5 = alt_kat_q3 + iqr_normal_carpan * alt_kat_iqr

# 3.0x IQR sınırları (aşırı uç tavanı)
alt_sinir_3_0 = alt_kat_q1 - iqr_ekstrem_carpan * alt_kat_iqr
ust_sinir_3_0 = alt_kat_q3 + iqr_ekstrem_carpan * alt_kat_iqr

satir_alt_1_5 = df["sub_category"].map(alt_sinir_1_5)
satir_ust_1_5 = df["sub_category"].map(ust_sinir_1_5)
satir_alt_3_0 = df["sub_category"].map(alt_sinir_3_0)
satir_ust_3_0 = df["sub_category"].map(ust_sinir_3_0)

normal_aralikta = (df["price"] >= satir_alt_1_5) & (df["price"] <= satir_ust_1_5)
ekstrem_aralikta = (df["price"] >= satir_alt_3_0) & (df["price"] <= satir_ust_3_0)
yorumu_var = df["review_count"].fillna(0) > 0

# rapor ve inceleme için adetleri ve örnek ürünleri silmeden önce ayırıyoruz
korunan_premium_mask = (~normal_aralikta) & ekstrem_aralikta & yorumu_var
silinen_yorumsuz_iqr_mask = (~normal_aralikta) & (~yorumu_var)
silinen_ekstrem_yorumlu_mask = (~ekstrem_aralikta) & yorumu_var

korunan_premium_sayisi = int(korunan_premium_mask.sum())
silinen_yorumsuz_iqr = int(silinen_yorumsuz_iqr_mask.sum())
silinen_ekstrem_yorumlu = int(silinen_ekstrem_yorumlu_mask.sum())

korunan_premium_ornek = df[korunan_premium_mask].sort_values("price", ascending=False).head(10)
silinen_ekstrem_ornek = df[silinen_ekstrem_yorumlu_mask].sort_values("price", ascending=False).head(10)

# filtreyi uygula: 1.5x içindekiler VEYA (3.0x içinde olup yorumu olanlar) kalsın
onceki = len(df)
df = df[normal_aralikta | (ekstrem_aralikta & yorumu_var)].copy()
silinen_aykiri_toplam = onceki - len(df)

# Çok az ürünü kalan niş alt kategorileri temizle (en az 20 ürün)
onceki = len(df)
alt_kat_sayilari = df["sub_category"].value_counts()
gecerli_alt_katlar = alt_kat_sayilari[alt_kat_sayilari >= 20].index
df = df[df["sub_category"].isin(gecerli_alt_katlar)].copy()
silinen_az_urunlu_kat = onceki - len(df)


# 5. Hedef sınıfı (target) oluşturma
if hedef_min_yorum is None:
    kullanilan_min_yorum = df["review_count"].median()
else:
    kullanilan_min_yorum = hedef_min_yorum

df["target"] = (
    (df["rating"].fillna(0) >= hedef_min_puan)
    & (df["review_count"].fillna(0) >= kullanilan_min_yorum)
).astype(int)

# 6. Eksik yorum ve puanları yönetme
# hiç yorum gelmemiş ürünlerin yorumunu ve puanını otomatik medyanla doldurmuyoruz, 0 bırakıyoruz
yorumu_olmayanlar = df["review_count"].isna() | (df["review_count"] == 0)
sifir_birakilan_yorum = int(df["review_count"].isna().sum())
df["review_count"] = df["review_count"].fillna(0).astype(int)

sifir_birakilan_puan = int((yorumu_olmayanlar & df["rating"].isna()).sum())
df.loc[yorumu_olmayanlar & df["rating"].isna(), "rating"] = 0.0

# sadece yorumu olduğu halde puanı eksik kalmış ürün varsa alt kategori medyanıyla dolduruyoruz
doldurulan_puan = int(df["rating"].isna().sum())
if doldurulan_puan > 0:
    alt_kat_medyan = df[df["rating"] > 0].groupby("sub_category")["rating"].median()
    df["rating"] = df["rating"].fillna(df["sub_category"].map(alt_kat_medyan))
    genel_medyan = df.loc[df["rating"] > 0, "rating"].median()
    df["rating"] = df["rating"].fillna(genel_medyan)

# 7. Binning (Kova Metodu) ile fiyat segmenti oluşturma
df["price_segment"] = pd.qcut(
    df["price"],
    q=3,
    labels=["Ekonomik", "Orta", "Premium"]
)

# 8. Min-Max normalizasyonu ile ağırlıklı quality_score hesaplama
norm_puan = minmax_normalizasyon(df["rating"])
norm_yorum = minmax_normalizasyon(np.log1p(df["review_count"]))
df["quality_score"] = (puan_agirligi * norm_puan + yorum_agirligi * norm_yorum).round(4)

# 9. Sütunları düzenleyip kaydetme (name başta, target en sonda)
son_df = df[[
    "name",
    "main_category",
    "sub_category",
    "price",
    "rating",
    "review_count",
    "price_segment",
    "quality_score",
    "target"
]].rename(columns={"main_category": "category"})

os.makedirs("data/processed", exist_ok=True)
son_df.to_csv(cikti_dosya, index=False)

# 10. Raporlama kısmı
son_satir_sayisi = len(son_df)
basarili_sayisi = int((son_df["target"] == 1).sum())
riskli_sayisi = int((son_df["target"] == 0).sum())

print("--- VERI TEMIZLEME RAPORU ---")
print("Ham veri satır sayısı:", ilk_satir_sayisi)
print("Silinen eksik (name/fiyat/kategori) satır:", silinen_eksik)
print("Silinen tekrarlı satır:", silinen_tekrar)
print("Silinen fiyatı <= 0 olan satır:", silinen_sifir_fiyat)
print(f"Alt kategori bazlı IQR uygulanan kategori sayısı: {alt_kat_iqr.shape[0]}")
print(f"1.5x - 3.0x arası yorumlu olduğu için KORUNAN premium satır: {korunan_premium_sayisi}")
print(f"1.5x dışı ve yorumsuz olduğu için SİLİNEN satır: {silinen_yorumsuz_iqr}")
print(f"3.0x üstü aşırı uç olduğu için SİLİNEN yorumlu satır: {silinen_ekstrem_yorumlu}")
print("Toplam silinen IQR aykırı satır:", silinen_aykiri_toplam)
print("Yorumu olmadığı için 0 bırakılan yorum:", sifir_birakilan_yorum)
print("Yorumu olmadığı için 0 bırakılan puan:", sifir_birakilan_puan)
print("Yorumu olup medyanla doldurulan eksik puan:", doldurulan_puan)
print("----------------------------")
print("Kalan son satır sayısı:", son_satir_sayisi)
print(f"Target 1 (Başarılı): {basarili_sayisi} (%{basarili_sayisi / son_satir_sayisi * 100:.2f})")
print(f"Target 0 (Riskli): {riskli_sayisi} (%{riskli_sayisi / son_satir_sayisi * 100:.2f})")
print(f"Target şartı: rating >= {hedef_min_puan} ve review_count >= {kullanilan_min_yorum}")
print(f"Quality Score ağırlıkları: puan={puan_agirligi}, yorum={yorum_agirligi}")
print("Kaydedilen dosya:", cikti_dosya)

print("\n--- [INCELEME] 1.5x-3.0x ARASI KORUNAN EN PAHALI 10 PREMIUM URUN ---")
for _, r in korunan_premium_ornek.iterrows():
    print(f"Fiyat: {r['price']:>10.2f} | Yorum: {int(r['review_count']):>6} | Puan: {r['rating']} | [{r['sub_category']}] {r['name'][:45]}")

print("\n--- [INCELEME] 3.0x USTU SILINEN EN PAHALI 10 YORUMLU URUN ---")
for _, r in silinen_ekstrem_ornek.iterrows():
    print(f"Fiyat: {r['price']:>10.2f} | Yorum: {int(r['review_count']):>6} | Puan: {r['rating']} | [{r['sub_category']}] {r['name'][:45]}")
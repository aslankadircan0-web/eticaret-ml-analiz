import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("reports/figures", exist_ok=True)
df = pd.read_csv("data/processed/clean_products.csv")

def kaydet(dosya, baslik):
    plt.title(baslik)
    plt.tight_layout()
    plt.savefig(f"reports/figures/{dosya}", dpi=200)
    plt.close()

print("Toplam ürün:", len(df))
print(df["target"].value_counts())

# 1. Hedef sınıf (0 ve 1) dağılımı
df["target"].value_counts().sort_index().plot(kind="bar", color=["red", "green"])
plt.xticks([0, 1], ["Riskli (0)", "Başarılı (1)"], rotation=0)
plt.xlabel("")
plt.ylabel("Ürün Sayısı")
kaydet("01_hedef_dagilimi.png", "Hedef Sınıf Dağılımı")

# 2. Kategorilere göre ortalama fiyat
df.groupby("category")["price"].mean().sort_values().plot(kind="barh", color="blue", figsize=(8, 5))
plt.xlabel("Ortalama Fiyat (INR)")
plt.ylabel("")
kaydet("02_kategori_fiyat.png", "Kategorilere Göre Ortalama Fiyat (INR)")

# 3. Puan dağılımı (puanı olan ürünler)
df[df["rating"] >= 0]["rating"].plot(kind="hist", bins=20, color="purple", edgecolor="white")
plt.axvline(4.0, color="red", linestyle="--", label="Başarı Eşiği (4.0)")
plt.xlabel("Puan")
plt.ylabel("Ürün Sayısı")
plt.legend()
kaydet("03_puan_dagilimi.png", "Ürün Puan Dağılımı")
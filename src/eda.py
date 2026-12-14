import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

VERI_YOLU = "data/processed/clean_products.csv"
CIKTI_KLASORU = "reports/figures"
sns.set_theme(style="whitegrid")


def main():
    os.makedirs(CIKTI_KLASORU, exist_ok=True)
    df = pd.read_csv(VERI_YOLU)

    print(f"Toplam Ürün: {len(df):,} | Kategori: {df['category'].nunique()} ana, {df['sub_category'].nunique()} alt")
    print(f"Target 1 (Başarılı): {(df['target'] == 1).sum():,} (%{(df['target'] == 1).mean() * 100:.2f})")
    print(f"Fiyat (INR) -> Medyan: {df['price'].median():.2f} | Ortalama: {df['price'].mean():.2f}")

    # 1. Hedef sınıf (0 ve 1) dağılımı
    sayim = df["target"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(["Riskli (0)", "Başarılı (1)"], sayim.values, color=["#E74C3C", "#2ECC71"], width=0.5)
    for bar, adet in zip(bars, sayim.values):
        ax.text(bar.get_x() + bar.get_width() / 2, adet + sayim.max() * 0.02,
                f"{adet:,}\n(%{adet / len(df) * 100:.1f})", ha="center", fontweight="bold")
    ax.set_ylim(0, sayim.max() * 1.18)
    ax.set_ylabel("Ürün Sayısı")
    ax.set_title("Hedef Sınıf (Target) Dağılımı", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{CIKTI_KLASORU}/01_hedef_dagilimi.png", dpi=200)
    plt.close()

    # 2. Kategorilere göre ortalama fiyat ve başarı oranı
    kat = df.groupby("category").agg(ort_fiyat=("price", "mean"), basari=("target", "mean"))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    kat["ort_fiyat"].sort_values().plot(kind="barh", ax=axes[0], color="#3498DB")
    axes[0].set_title("Kategorilere Göre Ortalama Fiyat (INR)", fontweight="bold")
    axes[0].set_xlabel("Ortalama Fiyat (INR)")

    (kat["basari"].sort_values() * 100).plot(kind="barh", ax=axes[1], color="#2ECC71")
    axes[1].set_title("Kategorilere Göre Başarı Oranı (%)", fontweight="bold")
    axes[1].set_xlabel("Başarılı Ürün Oranı (%)")
    plt.tight_layout()
    plt.savefig(f"{CIKTI_KLASORU}/02_kategori_analizi.png", dpi=200)
    plt.close()

    # 3. Puan dağılımı ve fiyat segmentine göre başarı
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    puanli = df[df["rating"] > 0]
    axes[0].hist(puanli["rating"], bins=25, color="#9B59B6", edgecolor="white")
    axes[0].axvline(4.0, color="#E74C3C", linestyle="--", lw=2, label="Başarı Eşiği (4.0)")
    axes[0].set_title("Ürün Puan Dağılımı (Rating > 0)", fontweight="bold")
    axes[0].set_xlabel("Puan")
    axes[0].set_ylabel("Ürün Sayısı")
    axes[0].legend()

    seg = df.groupby("price_segment")["target"].mean().reindex(["Ekonomik", "Orta", "Premium"]) * 100
    ax_s = seg.plot(kind="bar", ax=axes[1], color=["#3498DB", "#F39C12", "#8E44AD"], rot=0, width=0.5)
    ax_s.bar_label(ax_s.containers[0], fmt="%%%.1f", padding=3, fontweight="bold")
    axes[1].set_ylim(0, seg.max() * 1.2)
    axes[1].set_title("Fiyat Segmentine Göre Başarı Oranı (%)", fontweight="bold")
    axes[1].set_xlabel("Fiyat Segmenti")
    axes[1].set_ylabel("Başarılı Ürün Oranı (%)")
    plt.tight_layout()
    plt.savefig(f"{CIKTI_KLASORU}/03_puan_ve_segment.png", dpi=200)
    plt.close()

    # 4. IQR aykırı değer temizliği sonrası fiyat dağılımı
    plt.figure(figsize=(8, 4.5))
    alt_95 = df[df["price"] <= df["price"].quantile(0.95)]["price"]
    plt.hist(alt_95, bins=35, color="#2980B9", edgecolor="white")
    plt.axvline(df["price"].median(), color="#2ECC71", linestyle="--", lw=2, label=f"Medyan ({df['price'].median():.0f} INR)")
    plt.axvline(df["price"].mean(), color="#E74C3C", linestyle=":", lw=2, label=f"Ortalama ({df['price'].mean():.0f} INR)")
    plt.xlabel("Fiyat (INR) — %95 Alt Dilim")
    plt.ylabel("Ürün Sayısı")
    plt.title("IQR Temizliği Sonrası Fiyat Dağılımı", fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{CIKTI_KLASORU}/04_fiyat_dagilimi.png", dpi=200)
    plt.close()

    print(f"[OK] 4 EDA grafiği '{CIKTI_KLASORU}' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
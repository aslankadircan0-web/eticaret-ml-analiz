import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

TEMIZ_VERI_YOLU = "data/processed/clean_products.csv"
HAM_VERI_YOLU = "data/raw/Amazon-Products.csv"
GRAFIK_KLASORU = "reports/figures"

sns.set_theme(style="whitegrid", font_scale=1.05)
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300


def fiyat_temizle(sutun):
    temiz = sutun.astype(str).str.replace(",", "", regex=False)
    temiz = temiz.str.replace(r"[^\d.]", "", regex=True)
    return pd.to_numeric(temiz, errors="coerce")


def grafik_1_hedef_dagilimi(df):
    sayim = df["target"].value_counts().sort_index()
    toplam = len(df)
    etiketler = ["Riskli / Olumsuz (0)", "Başarılı / Olumlu (1)"]
    renkler = ["#E74C3C", "#2ECC71"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Bar grafiği
    bars = axes[0].bar(etiketler, sayim.values, color=renkler, width=0.55, edgecolor="black", alpha=0.9)
    axes[0].set_title("Hedef Sınıf (Target) Adet Dağılımı", fontweight="bold")
    axes[0].set_ylabel("Ürün Sayısı")
    axes[0].set_ylim(0, sayim.max() * 1.18)

    for bar, adet in zip(bars, sayim.values):
        oran = adet / toplam * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + sayim.max() * 0.02,
            f"{adet:,}\n(%{oran:.2f})",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    # Pasta grafiği
    axes[1].pie(
        sayim.values,
        labels=etiketler,
        autopct="%1.2f%%",
        startangle=140,
        colors=renkler,
        explode=(0, 0.05),
        textprops={"fontsize": 11, "fontweight": "bold"},
    )
    axes[1].set_title(f"Sınıf Dengesi (Toplam: {toplam:,} Ürün)", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(GRAFIK_KLASORU, "01_hedef_sinif_dagilimi.png"), bbox_inches="tight")
    plt.close()


def grafik_2_kategori_analizi(df):
    kat_ozet = (
        df.groupby("category")
        .agg(
            urun_sayisi=("price", "count"),
            ort_fiyat=("price", "mean"),
            medyan_fiyat=("price", "median"),
            basari_orani=("target", "mean"),
        )
        .sort_values("ort_fiyat", ascending=True)
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))

    # Sol: Ortalama vs Medyan Fiyat
    y_pos = np.arange(len(kat_ozet))
    axes[0].barh(y_pos + 0.18, kat_ozet["ort_fiyat"], height=0.35, label="Ortalama Fiyat", color="#3498DB")
    axes[0].barh(y_pos - 0.18, kat_ozet["medyan_fiyat"], height=0.35, label="Medyan Fiyat", color="#1ABC9C")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(kat_ozet.index)
    axes[0].set_xlabel("Fiyat (INR)")
    axes[0].set_title("Kategorilere Göre Ortalama ve Medyan Fiyat", fontweight="bold")
    axes[0].legend()

    # Sağ: Kategorilere Göre Başarı Oranı (%)
    kat_basari = kat_ozet.sort_values("basari_orani", ascending=True)
    renkler = plt.cm.viridis(np.linspace(0.25, 0.85, len(kat_basari)))
    bars = axes[1].barh(kat_basari.index, kat_basari["basari_orani"] * 100, color=renkler)
    axes[1].set_xlabel("Başarılı Ürün Oranı (%)")
    axes[1].set_title("Kategorilere Göre Başarı Oranı (Target = 1)", fontweight="bold")
    axes[1].set_xlim(0, (kat_basari["basari_orani"].max() * 100) * 1.18)

    for bar in bars:
        genislik = bar.get_width()
        axes[1].text(genislik + 0.4, bar.get_y() + bar.get_height() / 2, f"%{genislik:.1f}", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(GRAFIK_KLASORU, "02_kategori_fiyat_ve_basari.png"), bbox_inches="tight")
    plt.close()


def grafik_3_puan_ve_segment(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Sol: Puan dağılımı (puanı > 0 olan ürünler)
    puanli = df[df["rating"] > 0]
    puansiz_sayisi = int((df["rating"] == 0).sum())

    axes[0].hist(puanli["rating"], bins=25, color="#9B59B6", edgecolor="white", alpha=0.88)
    axes[0].axvline(4.0, color="#E74C3C", linestyle="--", linewidth=2, label="Hedef Puan Eşiği (4.0)")
    axes[0].axvline(puanli["rating"].mean(), color="#2C3E50", linestyle=":", linewidth=2,
                    label=f"Ortalama ({puanli['rating'].mean():.2f})")
    axes[0].set_title(f"Ürün Puan Dağılımı (Puanlı: {len(puanli):,} | Puansız/0: {puansiz_sayisi:,})", fontweight="bold")
    axes[0].set_xlabel("Ürün Puanı (Rating)")
    axes[0].set_ylabel("Ürün Sayısı")
    axes[0].legend()

    # Sağ: Fiyat segmentine göre başarı oranı
    seg_sira = ["Ekonomik", "Orta", "Premium"]
    seg_ozet = df.groupby("price_segment")["target"].agg(["count", "mean"]).reindex(seg_sira)
    bars = axes[1].bar(seg_ozet.index, seg_ozet["mean"] * 100, color=["#3498DB", "#F39C12", "#8E44AD"], width=0.5, edgecolor="black")
    axes[1].set_title("Fiyat Segmentine Göre Başarı Oranı (Target = 1)", fontweight="bold")
    axes[1].set_ylabel("Başarılı Ürün Oranı (%)")
    axes[1].set_ylim(0, (seg_ozet["mean"].max() * 100) * 1.25)

    for bar, (_, satir) in zip(bars, seg_ozet.iterrows()):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"%{satir['mean']*100:.2f}\n(n={int(satir['count']):,})",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(os.path.join(GRAFIK_KLASORU, "03_puan_ve_segment_dagilimi.png"), bbox_inches="tight")
    plt.close()


def grafik_4_fiyat_ve_aykiri_ozet(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Sol: Temizlenmiş fiyat dağılımı (log ölçekli)
    log_fiyat = np.log10(df["price"])
    axes[0].hist(log_fiyat, bins=40, color="#2980B9", edgecolor="white", alpha=0.88)
    axes[0].set_title("Temizlik Sonrası Fiyat Dağılımı (Log10 Ölçeği)", fontweight="bold")
    axes[0].set_xlabel("Log10(Fiyat)")
    axes[0].set_ylabel("Ürün Sayısı")

    # Sağ: Hedef sınıfa göre fiyat kutu grafiği (99. yüzdelik kırpılmış görsel netlik için)
    ust_sinir = df["price"].quantile(0.95)
    df_gorsel = df[df["price"] <= ust_sinir].copy()
    df_gorsel["Durum"] = df_gorsel["target"].map({0: "Riskli (0)", 1: "Başarılı (1)"})

    sns.boxplot(
        data=df_gorsel,
        x="Durum",
        y="price",
        hue="Durum",
        palette={"Riskli (0)": "#E74C3C", "Başarılı (1)": "#2ECC71"},
        legend=False,
        ax=axes[1],
        showfliers=False,
    )
    axes[1].set_title("Hedef Sınıflara Göre Fiyat Dağılımı (IQR Temizliği Sonrası)", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Fiyat (INR)")

    plt.tight_layout()
    plt.savefig(os.path.join(GRAFIK_KLASORU, "04_fiyat_dagilimi_ve_aykiri_ozet.png"), bbox_inches="tight")
    plt.close()


def grafik_5_ham_veri_karsilastirma(temiz_df):
    if not os.path.exists(HAM_VERI_YOLU):
        print(f"[BILGI] '{HAM_VERI_YOLU}' bulunamadı. İndirim oranı ve ham/temiz fiyat kıyası atlandı.")
        print("        Olcay'dan ham CSV'yi data/raw/ klasörüne koyarsan bu grafikler de otomatik üretilir.")
        return

    ham_df = pd.read_csv(HAM_VERI_YOLU, usecols=["main_category", "actual_price", "discount_price"])
    ham_df["actual"] = fiyat_temizle(ham_df["actual_price"])
    ham_df["discount"] = fiyat_temizle(ham_df["discount_price"])
    ham_df["raw_price"] = ham_df["discount"].fillna(ham_df["actual"])

    # İndirim oranı hesaplama
    gecerli = ham_df[(ham_df["actual"] > 0) & (ham_df["discount"] > 0) & (ham_df["discount"] <= ham_df["actual"])].copy()
    gecerli["indirim_orani"] = (gecerli["actual"] - gecerli["discount"]) / gecerli["actual"] * 100

    kat_indirim = gecerli.groupby("main_category")["indirim_orani"].mean().sort_values(ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Sol: Kategorilere göre ortalama indirim oranı
    bars = axes[0].barh(kat_indirim.index, kat_indirim.values, color="#E67E22")
    axes[0].set_title("Kategorilere Göre Ortalama İndirim Oranı (%)", fontweight="bold")
    axes[0].set_xlabel("Ortalama İndirim (%)")
    for bar in bars:
        w = bar.get_width()
        axes[0].text(w + 0.5, bar.get_y() + bar.get_height() / 2, f"%{w:.1f}", va="center", fontsize=9)

    # Sağ: Temizlik öncesi vs sonrası özet metrikler
    ham_fiyat = ham_df["raw_price"].dropna()
    ham_fiyat = ham_fiyat[ham_fiyat > 0]
    kategoriler = ["Satır Sayısı", "Maks. Fiyat (INR)", "Ort. Fiyat (INR)"]
    once = [len(ham_df), ham_fiyat.max(), ham_fiyat.mean()]
    sonra = [len(temiz_df), temiz_df["price"].max(), temiz_df["price"].mean()]

    x = np.arange(len(kategoriler))
    axes[1].bar(x - 0.18, once, width=0.35, label="Temizlik Öncesi (Ham)", color="#95A5A6")
    axes[1].bar(x + 0.18, sonra, width=0.35, label="Temizlik Sonrası (IQR)", color="#2ECC71")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(kategoriler)
    axes[1].set_ylabel("Değer (Log Ölçeği)")
    axes[1].set_title("Aykırı Değer Temizliği Öncesi vs. Sonrası", fontweight="bold")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(GRAFIK_KLASORU, "05_indirim_ve_temizlik_oncesi_sonrasi.png"), bbox_inches="tight")
    plt.close()
    print("[OK] Ham veri grafikleri (indirim oranı & temizlik öncesi/sonrası) üretildi.")


def main():
    os.makedirs(GRAFIK_KLASORU, exist_ok=True)
    df = pd.read_csv(TEMIZ_VERI_YOLU)

    print("=" * 60)
    print("KEŞİFSEL VERİ ANALİZİ (EDA) ÖZET RAPORU")
    print("=" * 60)
    print(f"Toplam Temiz Ürün Sayısı : {len(df):,}")
    print(f"Kategori Sayısı          : {df['category'].nunique()} ana | {df['sub_category'].nunique()} alt kategori")
    print(f"Target 1 (Başarılı)      : {(df['target'] == 1).sum():,} (%{(df['target'] == 1).mean()*100:.2f})")
    print(f"Target 0 (Riskli)        : {(df['target'] == 0).sum():,} (%{(df['target'] == 0).mean()*100:.2f})")
    print(f"Fiyat Özeti (INR)        : Min={df['price'].min():.2f} | Medyan={df['price'].median():.2f} | Ort={df['price'].mean():.2f} | Maks={df['price'].max():.2f}")
    print(f"Puan Özeti (Rating > 0)  : Ort={df.loc[df['rating'] > 0, 'rating'].mean():.2f} | Medyan={df.loc[df['rating'] > 0, 'rating'].median():.2f}")
    print(f"Yorum Sayısı Medyanı     : {df['review_count'].median():.0f} | Maks={df['review_count'].max():,}")
    print("=" * 60)

    grafik_1_hedef_dagilimi(df)
    grafik_2_kategori_analizi(df)
    grafik_3_puan_ve_segment(df)
    grafik_4_fiyat_ve_aykiri_ozet(df)
    grafik_5_ham_veri_karsilastirma(df)

    print(f"[TAMAMLANDI] Tüm EDA grafikleri '{GRAFIK_KLASORU}' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
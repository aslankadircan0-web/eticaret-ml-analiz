import os
import joblib
import pandas as pd
from src.models import VARSAYILAN_MODEL_YOLU, MIN_YAPRAK_ORNEK, egit_ve_degerlendir
from src.pipeline import ozellik_uret

MODEL_YOLU = VARSAYILAN_MODEL_YOLU


def yeni_satici_simule_et(urun_adi, kategori, alt_kategori, fiyat, paket):
    ornek = pd.DataFrame(
        [{"name": urun_adi, "category": kategori, "sub_category": alt_kategori, "price": fiyat}]
    )
    ornek_ozellikli, _ = ozellik_uret(ornek, paket["alt_kategori_ort"])
    X_ornek = paket["on_isleyici"].transform(ornek_ozellikli)

    agac_olasilik = paket["agac_model"].predict_proba(X_ornek)[0][1]
    ysa_olasilik = paket["ysa_model"].predict_proba(X_ornek)[0][1]

    print(f"\nÜrün: {urun_adi} | Kategori: {alt_kategori} | Fiyat: {fiyat} TL")
    print(
        f"  -> Karar Ağacı Tahmini : {'OLUMLU (1)' if agac_olasilik >= 0.28 else 'RİSKLİ (0)'} "
        f"(Olumlu olasılığı: %{agac_olasilik*100:.1f})"
    )
    print(
        f"  -> YSA (MLP) Tahmini    : {'OLUMLU (1)' if ysa_olasilik >= 0.28 else 'RİSKLİ (0)'} "
        f"(Olumlu olasılığı: %{ysa_olasilik*100:.1f})"
    )


def etkilesimli_simulasyon_calistir(paket):
    alt_kategori_ort = paket["alt_kategori_ort"]
    ana_kategoriler = paket["ana_kategori"]
    print("\n--- Kendi Ürününüzü Test Edin ---")
    print("Ürün adını 'q' yazarak programdan çıkabilirsiniz.")

    while True:
        

        
        print(f"\nAna Kategoriler;")
        for kategori in ana_kategoriler:
            print(f" - {kategori}")
        kategori = input("Ana Kategori: ").strip()
        
        print("\nAlt kategori ipuçları (eğitim verisindeki ortalama fiyatlar):")
        for alt_kat_ipucu, ort_fiyat in sorted(alt_kategori_ort.items()):
            print(f"  - {alt_kat_ipucu}: {ort_fiyat:.2f} TL")
        
        alt_kategori = input("Alt Kategori: ").strip()
        urun_adi = input("\nÜrün Adı: ").strip()
        if urun_adi.casefold() == "q":
            print("Program sonlandırılıyor.")
            break
        if not urun_adi:
            print("Ürün adı boş bırakılamaz.")
            continue
        while True:
            try:
                fiyat = float(input("Satış Fiyatı (TL): ").strip())
                break
            except ValueError:
                print("Lütfen fiyatı sayısal bir değer olarak girin.")

        yeni_satici_simule_et(urun_adi, kategori, alt_kategori, fiyat, paket)

        ort_fiyat = alt_kategori_ort.get(alt_kategori)
        if ort_fiyat is None:
            print(
                f"'{alt_kategori}' alt kategorisi için ortalama fiyat bulunamadı; "
                "fiyat karşılaştırması yapılamadı."
            )
        elif ort_fiyat == 0:
            print("Bu alt kategorinin ortalama fiyatı 0 TL; karşılaştırma yapılamadı.")
        elif fiyat > ort_fiyat:
            fark = (fiyat - ort_fiyat) / ort_fiyat * 100
            print(
                f"Fiyat, kategori ortalamasının %{fark:.1f} üzerinde "
                f"(ortalama: {ort_fiyat:.2f} TL)."
            )
        elif fiyat < ort_fiyat:
            fark = (ort_fiyat - fiyat) / ort_fiyat * 100
            print(
                f"Fiyat, kategori ortalamasının %{fark:.1f} altında "
                f"(ortalama: {ort_fiyat:.2f} TL)."
            )
        else:
            print(f"Fiyat kategori ortalamasına eşit ({ort_fiyat:.2f} TL).")


if __name__ == "__main__":
    egitim_gerekli = not os.path.exists(MODEL_YOLU)
    if not egitim_gerekli:
        paket = joblib.load(MODEL_YOLU)
        egitim_gerekli = (
            paket["agac_model"].get_params().get("min_samples_leaf")
            != MIN_YAPRAK_ORNEK
        )

    if egitim_gerekli:
        print("Model yok veya eski ayarla eğitilmiş; modeller yeniden eğitiliyor.")
        egit_ve_degerlendir()
        paket = joblib.load(MODEL_YOLU)

    print("--- SENARYO 1: Ekonomik Kablolu Kulaklık ---")
    yeni_satici_simule_et(
        urun_adi="Champ 01 Wired In Ear Earphone with Mic (Black)",
        kategori="tv, audio & cameras",
        alt_kategori="Headphones",
        fiyat=55.0,
        paket=paket,
    )

    print("\n--- SENARYO 2: Kablosuz Gaming Kulaklık ---")
    yeni_satici_simule_et(
        urun_adi="Wings Phantom 760 Wireless Earphones, Earbuds with Low Latency 40 ms, Sync App Support, Gaming Designed case with LED Ligh...",
        kategori="tv, audio & cameras",
        alt_kategori="Headphones",
        fiyat=1099.0,
        paket=paket,
    )

    etkilesimli_simulasyon_calistir(paket)
import os
import joblib
import pandas as pd
from src.models import MIN_YAPRAK_ORNEK, VARSAYILAN_MODEL_YOLU, egit_ve_degerlendir
from src.pipeline import ozellik_uret

MODEL_YOLU = VARSAYILAN_MODEL_YOLU


def yeni_satici_simule_et(urun_adi, kategori, alt_kategori, fiyat, paket):
    ornek = pd.DataFrame([{"name": urun_adi, "category": kategori, "sub_category": alt_kategori, "price": fiyat}])
    X_ornek = paket["on_isleyici"].transform(ozellik_uret(ornek, paket["alt_kategori_ort"])[0])
    print(f"\nÜrün: {urun_adi} | Kategori: {alt_kategori} | Fiyat: {fiyat} TL")
    for ad, anahtar in [("Karar Ağacı Tahmini ", "agac_model"), ("YSA (MLP) Tahmini    ", "ysa_model")]:
        p = paket[anahtar].predict_proba(X_ornek)[0][1]
        print(f"  -> {ad}: {'OLUMLU (1)' if p >= 0.28 else 'RİSKLİ (0)'} (Olumlu olasılığı: %{p*100:.1f})")


def etkilesimli_simulasyon_calistir(paket):
    alt_ort = paket["alt_kategori_ort"]
    print("\n--- Kendi Ürününüzü Test Edin ---\nÜrün adını 'q' yazarak programdan çıkabilirsiniz.")
    while True:
        print("\nAna Kategoriler;\n" + "\n".join(f" - {k}" for k in paket["ana_kategori"]))
        kategori = input("Ana Kategori: ").strip()
        print("\nAlt kategori ipuçları (eğitim verisindeki ortalama fiyatlar):")
        print("\n".join(f"  - {k}: {v:.2f} TL" for k, v in sorted(alt_ort.items())))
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
        ort = alt_ort.get(alt_kategori)
        if ort is None:
            print(f"'{alt_kategori}' alt kategorisi için ortalama fiyat bulunamadı; fiyat karşılaştırması yapılamadı.")
        elif ort == 0:
            print("Bu alt kategorinin ortalama fiyatı 0 TL; karşılaştırma yapılamadı.")
        elif fiyat == ort:
            print(f"Fiyat kategori ortalamasına eşit ({ort:.2f} TL).")
        else:
            yon = "üzerinde" if fiyat > ort else "altında"
            print(f"Fiyat, kategori ortalamasının %{abs(fiyat - ort) / ort * 100:.1f} {yon} (ortalama: {ort:.2f} TL).")


if __name__ == "__main__":
    paket = joblib.load(MODEL_YOLU) if os.path.exists(MODEL_YOLU) else None
    if not paket or paket["agac_model"].get_params().get("min_samples_leaf") != MIN_YAPRAK_ORNEK:
        print("Model yok veya eski ayarla eğitilmiş; modeller yeniden eğitiliyor.")
        egit_ve_degerlendir()
        paket = joblib.load(MODEL_YOLU)

    senaryolar = [
        ("--- SENARYO 1: Bluetooth Kulaklık (Karar Ağacı Olumlu, YSA Riskli) ---", "boAt Rockerz 450 Pro Bluetooth Wireless On Ear Headphones with Mic with 70 Hours Battery, 40Mm Drivers, Bluetooth V5.0 Pad...", "tv, audio & cameras", "Headphones", 3990.0),
        ("\n--- SENARYO 2: Profesyonel Stüdyo Kulaklığı (Karar Ağacı Riskli, YSA Olumlu) ---", "Sony MDR-7506 Professional Wired On Ear Headphones with Mic (Black) (Best Compatible with Professional Cinema Line Camera)", "tv, audio & cameras", "Headphones", 7490.0),
    ]
    for baslik, ad, kat, alt_kat, fiyat in senaryolar:
        print(baslik)
        yeni_satici_simule_et(ad, kat, alt_kat, fiyat, paket)

    etkilesimli_simulasyon_calistir(paket)
import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    classification_report,
)

# Doğrudan "python src/evaluate.py" veya "python -m src.evaluate" ile sorunsuz çalışması için
PROJE_KOKU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJE_KOKU not in sys.path:
    sys.path.insert(0, PROJE_KOKU)

try:
    from src.models import AGAC_KARAR_ESIGI, YSA_KARAR_ESIGI, VARSAYILAN_MODEL_YOLU
except ImportError:
    AGAC_KARAR_ESIGI = 0.28
    YSA_KARAR_ESIGI = 0.28
    VARSAYILAN_MODEL_YOLU = "data/processed/trained_models.joblib"

RAPOR_KLASORU = "reports"
GRAFIK_KLASORU = os.path.join(RAPOR_KLASORU, "figures")

sns.set_theme(style="whitegrid", font_scale=1.05)
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300


def ozellik_adini_guzellestir(ham_ad):
    if ham_ad == "num__price":
        return ("Fiyat (price)", "Sayısal")
    if ham_ad == "num__name_length":
        return ("Başlık Uzunluğu (karakter)", "Metin Özelliği")
    if ham_ad == "num__word_count":
        return ("Başlık Kelime Sayısı", "Metin Özelliği")
    if ham_ad == "num__price_to_subcat_ratio":
        return ("Alt Kategori Fiyat Oranı", "Sayısal")
    if ham_ad.startswith("cat__category_"):
        return (f"Kategori: {ham_ad.replace('cat__category_', '')}", "Kategori")
    if ham_ad.startswith("cat__sub_category_"):
        return (f"Alt Kat.: {ham_ad.replace('cat__sub_category_', '')}", "Kategori")
    if ham_ad.startswith("tfidf__"):
        return (f"Kelime: \"{ham_ad.replace('tfidf__', '')}\"", "TF-IDF Kelime")
    return (ham_ad, "Diğer")


def metrikleri_hesapla(model, X_test, y_test, esik, model_adi):
    y_olasilik = model.predict_proba(X_test)[:, 1]
    y_tahmin = (y_olasilik >= esik).astype(int)

    metrikler = {
        "Model": model_adi,
        "Eşik": esik,
        "Accuracy": accuracy_score(y_test, y_tahmin),
        "Precision": precision_score(y_test, y_tahmin, zero_division=0),
        "Recall": recall_score(y_test, y_tahmin, zero_division=0),
        "F1-Score": f1_score(y_test, y_tahmin, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_olasilik),
    }
    return metrikler, y_tahmin, y_olasilik


def grafik_6_metrik_karsilastirma(metrik_df):
    metrik_listesi = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    x = np.arange(len(metrik_listesi))
    genislik = 0.35

    fig, ax = plt.subplots(figsize=(11, 5.5))
    b1 = ax.bar(x - genislik / 2, metrik_df.loc[0, metrik_listesi].values, genislik, label=metrik_df.loc[0, "Model"], color="#3498DB")
    b2 = ax.bar(x + genislik / 2, metrik_df.loc[1, metrik_listesi].values, genislik, label=metrik_df.loc[1, "Model"], color="#E67E22")

    ax.set_ylabel("Skor (0 - 1)")
    ax.set_title("Karar Ağacı vs. Yapay Sinir Ağı (MLP) Performans Karşılaştırması", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrik_listesi, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.legend(loc="upper right")

    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(GRAFIK_KLASORU, "06_model_metrik_karsilastirma.png"), bbox_inches="tight")
    plt.close()


def grafik_7_confusion_matrix(y_test, tahminler_listesi):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sinif_etiketleri = ["Riskli (0)", "Başarılı (1)"]

    for ax, (model_adi, y_tahmin, cmap) in zip(axes, tahminler_listesi):
        cm = confusion_matrix(y_test, y_tahmin)
        cm_oran = cm / cm.sum(axis=1, keepdims=True) * 100

        annot = np.empty_like(cm, dtype=object)
        for i in range(2):
            for j in range(2):
                annot[i, j] = f"{cm[i, j]:,}\n(%{cm_oran[i, j]:.1f})"

        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap=cmap,
            cbar=False,
            xticklabels=sinif_etiketleri,
            yticklabels=sinif_etiketleri,
            annot_kws={"size": 12, "fontweight": "bold"},
            ax=ax,
        )
        ax.set_title(f"Confusion Matrix — {model_adi}", fontweight="bold")
        ax.set_xlabel("Tahmin Edilen Sınıf")
        ax.set_ylabel("Gerçek Sınıf")

    plt.tight_layout()
    plt.savefig(os.path.join(GRAFIK_KLASORU, "07_confusion_matrix.png"), bbox_inches="tight")
    plt.close()


def grafik_8_roc_egri(y_test, agac_olasilik, ysa_olasilik, agac_adi, ysa_adi):
    fpr_a, tpr_a, _ = roc_curve(y_test, agac_olasilik)
    auc_a = roc_auc_score(y_test, agac_olasilik)

    fpr_y, tpr_y, _ = roc_curve(y_test, ysa_olasilik)
    auc_y = roc_auc_score(y_test, ysa_olasilik)

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    ax.plot(fpr_a, tpr_a, color="#2980B9", lw=2.5, label=f"{agac_adi} (AUC = {auc_a:.4f})")
    ax.plot(fpr_y, tpr_y, color="#E67E22", lw=2.5, label=f"{ysa_adi} (AUC = {auc_y:.4f})")
    ax.plot([0, 1], [0, 1], color="#7F8C8D", lw=1.5, linestyle="--", label="Rastgele Tahmin (AUC = 0.5000)")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate (Yanlış Pozitif Oranı)")
    ax.set_ylabel("True Positive Rate (Doğru Pozitif Oranı / Recall)")
    ax.set_title("ROC Eğrisi Karşılaştırması: Karar Ağacı vs. Yapay Sinir Ağı", fontweight="bold")
    ax.legend(loc="lower right", fontsize=10.5)

    plt.tight_layout()
    plt.savefig(os.path.join(GRAFIK_KLASORU, "08_roc_egri_karsilastirma.png"), bbox_inches="tight")
    plt.close()


def grafik_9_feature_importance(agac_model, on_isleyici, top_n=15):
    ozellik_adlari = on_isleyici.get_feature_names_out()
    onemler = agac_model.feature_importances_

    sirali_indeks = np.argsort(onemler)[::-1][:top_n]
    secilen_adlar = [ozellik_adlari[i] for i in sirali_indeks]
    secilen_onemler = onemler[sirali_indeks]

    temiz_adlar = []
    gruplar = []
    for ad in secilen_adlar:
        guzel_ad, grup = ozellik_adini_guzellestir(ad)
        temiz_adlar.append(guzel_ad)
        gruplar.append(grup)

    renk_haritasi = {
        "Sayısal": "#2980B9",
        "Metin Özelliği": "#8E44AD",
        "Kategori": "#16A085",
        "TF-IDF Kelime": "#E67E22",
        "Diğer": "#7F8C8D",
    }
    bar_renkleri = [renk_haritasi[g] for g in gruplar]

    # En yüksek değer en üstte olacak şekilde ters çevir
    temiz_adlar = temiz_adlar[::-1]
    secilen_onemler = secilen_onemler[::-1]
    bar_renkleri = bar_renkleri[::-1]

    fig, ax = plt.subplots(figsize=(11, 7))
    bars = ax.barh(temiz_adlar, secilen_onemler, color=bar_renkleri, edgecolor="black", alpha=0.9)
    ax.set_xlabel("Özellik Önem Skoru (Gini Importance)")
    ax.set_title(f"Karar Ağacı — Başarıyı Belirleyen En Önemli {top_n} Özellik", fontweight="bold")
    ax.set_xlim(0, max(secilen_onemler) * 1.18)

    for bar in bars:
        w = bar.get_width()
        ax.text(w + max(secilen_onemler) * 0.01, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=9, fontweight="bold")

    # Renk efsanesi (legend)
    mevcut_gruplar = list(dict.fromkeys(gruplar))
    handles = [plt.Rectangle((0, 0), 1, 1, color=renk_haritasi[g]) for g in mevcut_gruplar]
    ax.legend(handles, mevcut_gruplar, title="Özellik Türü", loc="lower right")

    plt.tight_layout()
    plt.savefig(os.path.join(GRAFIK_KLASORU, "09_feature_importance_top15.png"), bbox_inches="tight")
    plt.close()

    print("\n--- KARAR AĞACI EN ÖNEMLİ 15 ÖZELLİK ---")
    for sira, (ad, skor) in enumerate(zip(temiz_adlar[::-1], secilen_onemler[::-1]), 1):
        print(f"{sira:>2}. {ad:<38} : {skor:.4f}")


def grafik_10_ysa_loss_curve(ysa_model):
    loss_degerleri = getattr(ysa_model, "loss_curve_", None)
    val_skorlari = getattr(ysa_model, "validation_scores_", None)

    if not loss_degerleri:
        print("[UYARI] YSA modelinde loss_curve_ bulunamadı.")
        return

    epochlar = np.arange(1, len(loss_degerleri) + 1)

    if val_skorlari:
        fig, ax1 = plt.subplots(figsize=(10, 5.5))
        l1 = ax1.plot(epochlar, loss_degerleri, color="#C0392B", lw=2.5, marker="o", markersize=4, label="Eğitim Kaybı (Training Loss)")
        ax1.set_xlabel("İterasyon (Epoch)")
        ax1.set_ylabel("Kayıp (Log-Loss)", color="#C0392B", fontweight="bold")
        ax1.tick_params(axis="y", labelcolor="#C0392B")

        ax2 = ax1.twinx()
        l2 = ax2.plot(epochlar, val_skorlari, color="#27AE60", lw=2.2, linestyle="--", marker="s", markersize=4, label="Doğrulama Skoru (Validation Accuracy)")
        ax2.set_ylabel("Doğrulama Doğruluğu", color="#27AE60", fontweight="bold")
        ax2.tick_params(axis="y", labelcolor="#27AE60")

        en_iyi_epoch = int(np.argmax(val_skorlari)) + 1
        ax1.axvline(en_iyi_epoch, color="#34495E", linestyle=":", lw=1.8, label=f"En İyi Doğrulama (Epoch {en_iyi_epoch})")

        cizgiler = l1 + l2 + [ax1.lines[-1]]
        etiketler = [c.get_label() for c in cizgiler]
        ax1.legend(cizgiler, etiketler, loc="center right")
        plt.title(f"Yapay Sinir Ağı (MLP {ysa_model.hidden_layer_sizes}) Eğitim Kaybı ve Early Stopping", fontweight="bold")
    else:
        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        ax.plot(epochlar, loss_degerleri, color="#C0392B", lw=2.5, marker="o", markersize=4)
        ax.set_xlabel("İterasyon (Epoch)")
        ax.set_ylabel("Eğitim Kaybı (Loss)")
        ax.set_title(f"Yapay Sinir Ağı (MLP {ysa_model.hidden_layer_sizes}) Loss Curve", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(GRAFIK_KLASORU, "10_ysa_loss_curve.png"), bbox_inches="tight")
    plt.close()


def main():
    os.makedirs(GRAFIK_KLASORU, exist_ok=True)

    print(f"Model paketi yükleniyor: {VARSAYILAN_MODEL_YOLU}")
    paket = joblib.load(VARSAYILAN_MODEL_YOLU)

    agac_model = paket["agac_model"]
    ysa_model = paket["ysa_model"]
    on_isleyici = paket["on_isleyici"]
    X_test = paket["X_test"]
    y_test = paket["y_test"]

    agac_adi = f"Karar Ağacı (depth={agac_model.max_depth})"
    ysa_adi = f"Yapay Sinir Ağı (MLP {ysa_model.hidden_layer_sizes})"

    agac_metrik, agac_tahmin, agac_olasilik = metrikleri_hesapla(
        agac_model, X_test, y_test, AGAC_KARAR_ESIGI, agac_adi
    )
    ysa_metrik, ysa_tahmin, ysa_olasilik = metrikleri_hesapla(
        ysa_model, X_test, y_test, YSA_KARAR_ESIGI, ysa_adi
    )

    metrik_df = pd.DataFrame([agac_metrik, ysa_metrik])
    metrik_csv = os.path.join(RAPOR_KLASORU, "model_metrikleri.csv")
    metrik_df.to_csv(metrik_csv, index=False)

    print("\n" + "=" * 75)
    print("MODEL KARŞILAŞTIRMA METRİK TABLOSU")
    print("=" * 75)
    print(metrik_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=" * 75)

    print(f"\n[{agac_adi}] Detaylı Sınıflandırma Raporu:")
    print(classification_report(y_test, agac_tahmin, target_names=["Riskli (0)", "Başarılı (1)"]))

    print(f"\n[{ysa_adi}] Detaylı Sınıflandırma Raporu:")
    print(classification_report(y_test, ysa_tahmin, target_names=["Riskli (0)", "Başarılı (1)"]))

    grafik_6_metrik_karsilastirma(metrik_df)
    grafik_7_confusion_matrix(
        y_test,
        [
            (agac_adi, agac_tahmin, "Blues"),
            (ysa_adi, ysa_tahmin, "Oranges"),
        ],
    )
    grafik_8_roc_egri(y_test, agac_olasilik, ysa_olasilik, agac_adi, ysa_adi)
    grafik_9_feature_importance(agac_model, on_isleyici, top_n=15)
    grafik_10_ysa_loss_curve(ysa_model)

    print(f"\n[TAMAMLANDI] Tüm değerlendirme grafikleri '{GRAFIK_KLASORU}' klasörüne, tablo '{metrik_csv}' dosyasına kaydedildi.")


if __name__ == "__main__":
    main()
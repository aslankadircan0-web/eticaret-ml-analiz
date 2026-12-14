import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, classification_report,
)
from src.models import AGAC_KARAR_ESIGI, YSA_KARAR_ESIGI, VARSAYILAN_MODEL_YOLU

RAPOR_KLASORU = "reports"
GRAFIK_KLASORU = f"{RAPOR_KLASORU}/figures"
sns.set_theme(style="whitegrid")


def metrik_hesapla(model, X_test, y_test, esik, ad):
    olasilik = model.predict_proba(X_test)[:, 1]
    tahmin = (olasilik >= esik).astype(int)
    sonuc = {
        "Model": ad,
        "Accuracy": accuracy_score(y_test, tahmin),
        "Precision": precision_score(y_test, tahmin, zero_division=0),
        "Recall": recall_score(y_test, tahmin, zero_division=0),
        "F1-Score": f1_score(y_test, tahmin, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, olasilik),
    }
    return sonuc, tahmin, olasilik


def main():
    os.makedirs(GRAFIK_KLASORU, exist_ok=True)
    paket = joblib.load(VARSAYILAN_MODEL_YOLU)

    agac, ysa = paket["agac_model"], paket["ysa_model"]
    on_isleyici, X_test, y_test = paket["on_isleyici"], paket["X_test"], paket["y_test"]

    agac_ad = f"Karar Ağacı (depth={agac.max_depth})"
    ysa_ad = f"YSA (MLP {ysa.hidden_layer_sizes})"

    m_agac, tah_agac, ol_agac = metrik_hesapla(agac, X_test, y_test, AGAC_KARAR_ESIGI, agac_ad)
    m_ysa, tah_ysa, ol_ysa = metrik_hesapla(ysa, X_test, y_test, YSA_KARAR_ESIGI, ysa_ad)

    metrik_df = pd.DataFrame([m_agac, m_ysa])
    metrik_df.to_csv(f"{RAPOR_KLASORU}/model_metrikleri.csv", index=False)
    print("\n--- MODEL KARŞILAŞTIRMA TABLOSU ---")
    print(metrik_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    for ad, tah in [(agac_ad, tah_agac), (ysa_ad, tah_ysa)]:
        print(f"\n[{ad}]\n", classification_report(y_test, tah, target_names=["Riskli (0)", "Başarılı (1)"]))

    # 5. Metrik karşılaştırma bar grafiği
    metrikler = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    ax = metrik_df.set_index("Model")[metrikler].T.plot(kind="bar", figsize=(10, 5), rot=0, color=["#3498DB", "#E67E22"])
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=2, fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Skor")
    ax.set_title("Karar Ağacı vs. Yapay Sinir Ağı Performans Karşılaştırması", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{GRAFIK_KLASORU}/05_metrik_karsilastirma.png", dpi=200)
    plt.close()

    # 6. Confusion Matrix (iki model yan yana)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    etiket = ["Riskli (0)", "Başarılı (1)"]
    for ax, (ad, tah, renk) in zip(axes, [(agac_ad, tah_agac, "Blues"), (ysa_ad, tah_ysa, "Oranges")]):
        sns.heatmap(confusion_matrix(y_test, tah), annot=True, fmt=",d", cmap=renk,
                    cbar=False, xticklabels=etiket, yticklabels=etiket, ax=ax)
        ax.set_title(ad, fontweight="bold")
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gerçek")
    plt.tight_layout()
    plt.savefig(f"{GRAFIK_KLASORU}/06_confusion_matrix.png", dpi=200)
    plt.close()

    # 7. Tek grafikte ROC Eğrisi kıyası
    fpr_a, tpr_a, _ = roc_curve(y_test, ol_agac)
    fpr_y, tpr_y, _ = roc_curve(y_test, ol_ysa)
    plt.figure(figsize=(7.5, 5.5))
    plt.plot(fpr_a, tpr_a, lw=2, color="#2980B9", label=f"{agac_ad} (AUC = {m_agac['ROC-AUC']:.4f})")
    plt.plot(fpr_y, tpr_y, lw=2, color="#E67E22", label=f"{ysa_ad} (AUC = {m_ysa['ROC-AUC']:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Rastgele (AUC = 0.50)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Eğrisi Karşılaştırması", fontweight="bold")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{GRAFIK_KLASORU}/07_roc_egri.png", dpi=200)
    plt.close()

    # 8. Karar Ağacı En Önemli 15 Özellik (Feature Importance)
    adlar = [
        a.replace("num__", "").replace("cat__category_", "Kat: ")
         .replace("cat__sub_category_", "Alt Kat: ").replace("tfidf__", "Kelime: ")
        for a in on_isleyici.get_feature_names_out()
    ]
    top15 = pd.Series(agac.feature_importances_, index=adlar).nlargest(15)
    print("--- EN ÖNEMLİ 15 ÖZELLİK ---\n", top15.round(4))
    plt.figure(figsize=(10, 6))
    top15.sort_values().plot(kind="barh", color="#16A085")
    plt.xlabel("Önem Skoru (Gini Importance)")
    plt.title("Karar Ağacı — En Önemli 15 Özellik", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{GRAFIK_KLASORU}/08_feature_importance.png", dpi=200)
    plt.close()

    # 9. YSA Eğitim Kaybı Eğrisi (Loss Curve)
    plt.figure(figsize=(8, 4.5))
    plt.plot(range(1, len(ysa.loss_curve_) + 1), ysa.loss_curve_, color="#C0392B", lw=2, marker="o", markersize=4)
    plt.xlabel("İterasyon (Epoch)")
    plt.ylabel("Eğitim Kaybı (Log-Loss)")
    plt.title(f"Yapay Sinir Ağı ({ysa.hidden_layer_sizes}) Loss Curve", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{GRAFIK_KLASORU}/09_ysa_loss_curve.png", dpi=200)
    plt.close()

    print(f"\n[OK] 5 değerlendirme grafiği '{GRAFIK_KLASORU}' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
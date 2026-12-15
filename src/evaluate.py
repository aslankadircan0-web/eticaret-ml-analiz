import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay

os.makedirs("reports/figures", exist_ok=True)
paket = joblib.load("data/processed/trained_models.joblib")

agac = paket["agac_model"]
ysa = paket["ysa_model"]
X_test = paket["X_test"]
y_test = paket["y_test"]

def kaydet(dosya, baslik):
    plt.title(baslik)
    plt.tight_layout()
    plt.savefig(f"reports/figures/{dosya}", dpi=200)
    plt.close()

# 1. Metrik raporu ve Confusion Matrix grafikleri
for ad, model, dosya in [("Karar Ağacı", agac, "04_cm_agac.png"), ("YSA (MLP)", ysa, "05_cm_ysa.png")]:
    olasilik = model.predict_proba(X_test)[:, 1]
    tahmin = (olasilik >= 0.28).astype(int)
    print(f"\n--- {ad} | ROC-AUC: {roc_auc_score(y_test, olasilik):.4f} ---")
    print(classification_report(y_test, tahmin, target_names=["Riskli", "Başarılı"]))
    ConfusionMatrixDisplay.from_predictions(y_test, tahmin, display_labels=["Riskli", "Başarılı"], cmap="Blues", values_format="d")
    plt.xlabel("Tahmin")
    plt.ylabel("Gerçek")
    kaydet(dosya, f"Confusion Matrix - {ad}")

# 2. Tek grafikte ROC Eğrisi kıyası
ax = plt.gca()
for ad, model in [("Karar Ağacı", agac), ("YSA (MLP)", ysa)]:
    RocCurveDisplay.from_estimator(model, X_test, y_test, name=ad, ax=ax)
plt.plot([0, 1], [0, 1], color="black", linestyle="--", label="Rastgele (0.50)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
kaydet("06_roc_egri.png", "ROC Eğrisi Karşılaştırması")

# 3. Karar Ağacı - En Önemli 15 Özellik
ozellikler = paket["on_isleyici"].get_feature_names_out()
onem = pd.Series(agac.feature_importances_, index=ozellikler).nlargest(15)
onem.sort_values().plot(kind="barh", color="blue", figsize=(9, 5))
plt.xlabel("Önem Skoru")
kaydet("07_feature_importance.png", "Karar Ağacı - En Önemli 15 Özellik")

# 4. YSA - Loss Curve
plt.plot(ysa.loss_curve_, color="red")
plt.xlabel("Epoch")
plt.ylabel("Loss")
kaydet("08_ysa_loss_curve.png", "YSA Eğitim Hatası (Loss Curve)")
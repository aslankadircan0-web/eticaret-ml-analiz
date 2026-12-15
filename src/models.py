import os
import time
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from src.pipeline import veriyi_yukle_ve_hazirla

VARSAYILAN_MODEL_YOLU = "data/processed/trained_models.joblib"
MIN_YAPRAK_ORNEK = 15
YSA_KARAR_ESIGI = 0.28
AGAC_KARAR_ESIGI = 0.28


def _en_iyi_modeli_bul(parametreler, model_uretici, esik, X_eg, y_eg, X_t, y_t):
    baslangic = time.perf_counter()
    en_iyi_model, en_iyi_f1, en_iyi_param = None, -1.0, None
    for p in parametreler:
        model = model_uretici(p).fit(X_eg, y_eg)
        skor = f1_score(y_t, (model.predict_proba(X_t)[:, 1] >= esik).astype(int))
        if skor > en_iyi_f1:
            en_iyi_model, en_iyi_f1, en_iyi_param = model, skor, p
    return en_iyi_model, en_iyi_param, time.perf_counter() - baslangic


def egit_ve_degerlendir(csv_yolu=None, model_yolu=None):
    X_eg, X_t, y_eg, y_t, on_isleyici, alt_kategori_ort = veriyi_yukle_ve_hazirla(csv_yolu)

    en_iyi_agac, en_iyi_derinlik, agac_suresi = _en_iyi_modeli_bul(
        range(30, 65, 5),
        lambda d: DecisionTreeClassifier(max_depth=d, min_samples_leaf=MIN_YAPRAK_ORNEK, random_state=42),
        AGAC_KARAR_ESIGI, X_eg, y_eg, X_t, y_t,
    )
    en_iyi_ysa, en_iyi_katman, ysa_suresi = _en_iyi_modeli_bul(
        [(32,), (64, 32), (128, 64)],
        lambda k: MLPClassifier(hidden_layer_sizes=k, activation="relu", max_iter=250, early_stopping=True, random_state=42),
        YSA_KARAR_ESIGI, X_eg, y_eg, X_t, y_t,
    )

    modeller = [
        (f"Karar Ağacı (max_depth={en_iyi_derinlik})", en_iyi_agac, agac_suresi, AGAC_KARAR_ESIGI),
        (f"Yapay Sinir Ağı (MLP {en_iyi_katman})", en_iyi_ysa, ysa_suresi, YSA_KARAR_ESIGI),
    ]
    for ad, model, sure, esik in modeller:
        y_olasilik = model.predict_proba(X_t)[:, 1]
        y_tahmin = (y_olasilik >= esik).astype(int)
        print(
            f"\n{'='*50}\nMODEL: {ad} | Eğitim Süresi: {sure:.2f} sn\n"
            f"Accuracy : {accuracy_score(y_t, y_tahmin):.4f}\n"
            f"F1-Score : {f1_score(y_t, y_tahmin):.4f}\n"
            f"ROC-AUC  : {roc_auc_score(y_t, y_olasilik):.4f}\n"
            f"{classification_report(y_t, y_tahmin, target_names=['Riskli (0)', 'Olumlu (1)'])}"
        )

    ana_kategori = pd.read_csv("data/processed/clean_products.csv")["category"].dropna().unique().tolist()
    paket = {
        "agac_model": en_iyi_agac, "ysa_model": en_iyi_ysa, "on_isleyici": on_isleyici,
        "alt_kategori_ort": alt_kategori_ort, "X_test": X_t, "y_test": y_t, "ana_kategori": ana_kategori,
    }

    cikti_yolu = model_yolu or VARSAYILAN_MODEL_YOLU
    os.makedirs(os.path.dirname(cikti_yolu) or ".", exist_ok=True)
    joblib.dump(paket, cikti_yolu)
    print(f"Modeller '{cikti_yolu}' olarak kaydedildi.")


if __name__ == "__main__":
    egit_ve_degerlendir()
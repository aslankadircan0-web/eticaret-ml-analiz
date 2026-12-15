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


def egit_ve_degerlendir(csv_yolu=None, model_yolu=None):
    (
        X_egitim,
        X_test,
        y_egitim,
        y_test,
        on_isleyici,
        alt_kategori_ort,
    ) = veriyi_yukle_ve_hazirla(csv_yolu)

    # 1. En iyi Decision Tree derinliğini bul (Overfitting kontrolü)
    en_iyi_agac = None
    en_iyi_f1 = -1.0
    en_iyi_derinlik = None

    baslangic_agac = time.perf_counter()
    for derinlik in [30, 35 ,40 ,45 ,50,55,60]:
        agac = DecisionTreeClassifier(
            max_depth=derinlik,
            min_samples_leaf=MIN_YAPRAK_ORNEK,
            random_state=42,
        )
        agac.fit(X_egitim, y_egitim)
        tahminler = (agac.predict_proba(X_test)[:, 1] >= AGAC_KARAR_ESIGI).astype(int)
        skor = f1_score(y_test, tahminler)
        if skor > en_iyi_f1:
            en_iyi_f1 = skor
            en_iyi_agac = agac
            en_iyi_derinlik = derinlik
    agac_suresi = time.perf_counter() - baslangic_agac

    # 2. En iyi Yapay Sinir Ağı (MLPClassifier) mimarisini bul
    en_iyi_ysa = None
    en_iyi_ysa_f1 = -1.0
    en_iyi_katman = None

    baslangic_ysa = time.perf_counter()
    for katman in [(32,), (64, 32), (128, 64)]:
        ysa = MLPClassifier(
            hidden_layer_sizes=katman,
            activation="relu",
            max_iter=250,
            early_stopping=True,
            random_state=42,
        )
        ysa.fit(X_egitim, y_egitim)
        tahminler = (ysa.predict_proba(X_test)[:, 1] >= YSA_KARAR_ESIGI).astype(int)
        skor = f1_score(y_test, tahminler)
        if skor > en_iyi_ysa_f1:
            en_iyi_ysa_f1 = skor
            en_iyi_ysa = ysa
            en_iyi_katman = katman
    ysa_suresi = time.perf_counter() - baslangic_ysa

    # 3. Karşılaştırma Raporu
    modeller = [
        (f"Karar Ağacı (max_depth={en_iyi_derinlik})", en_iyi_agac, agac_suresi),
        (f"Yapay Sinir Ağı (MLP {en_iyi_katman})", en_iyi_ysa, ysa_suresi),
    ]

    for model_adi, model, gecen_sure in modeller:
        y_olasilik = model.predict_proba(X_test)[:, 1]
        esik = YSA_KARAR_ESIGI if "MLP" in model_adi else AGAC_KARAR_ESIGI
        y_tahmin = (y_olasilik >= esik).astype(int)
        
        print(f"\n{'='*50}")
        print(f"MODEL: {model_adi} | Eğitim Süresi: {gecen_sure:.2f} sn")
        print(f"Accuracy : {accuracy_score(y_test, y_tahmin):.4f}")
        print(f"F1-Score : {f1_score(y_test, y_tahmin):.4f}")
        print(f"ROC-AUC  : {roc_auc_score(y_test, y_olasilik):.4f}")
        print(classification_report(y_test, y_tahmin, target_names=["Riskli (0)", "Olumlu (1)"]))

    df = pd.read_csv("data/processed/clean_products.csv")
    ana_kategori =[]
    for kategori in df["category"].dropna().unique():
        ana_kategori.append(kategori)

    # 4. Canlı simülasyon ve Emir'in grafikleri için her şeyi paketle
    paket = {
        "agac_model": en_iyi_agac,
        "ysa_model": en_iyi_ysa,
        "on_isleyici": on_isleyici,
        "alt_kategori_ort": alt_kategori_ort,
        "X_test": X_test,
        "y_test": y_test,
        "ana_kategori":ana_kategori,
    }

    if model_yolu is None:
        cikti_yolu = VARSAYILAN_MODEL_YOLU
    else:
        cikti_yolu = model_yolu

    klasor = os.path.dirname(cikti_yolu)
    if klasor:
        os.makedirs(klasor, exist_ok=True)

    joblib.dump(paket, cikti_yolu)
    print(f"Modeller '{cikti_yolu}' olarak kaydedildi.")


if __name__ == "__main__":
    egit_ve_degerlendir()
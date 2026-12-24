"""
degerlendirme.py - 4. ADIM: Performans ölçümü
=============================================
Modelin test setindeki tahminlerini gerçek cevaplarla karşılaştırır ve hesaplar:
  Accuracy, Sensitivity, Specificity, Precision, F1 Score, AUC, Confusion Matrix
Her sınıf "bire karşı hepsi" (one-vs-rest) mantığıyla ayrı ayrı değerlendirilir,
genel skor 4 sınıfın ortalamasıdır.
"""

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score


def metrikleri_hesapla(y_gercek, y_tahmin, y_olasilik, sinif_adlari):
    """Confusion matrix'ten her sınıf için TP, FN, FP, TN çıkarıp metrikleri hesaplar.
    Çok sınıflı durumda her sınıf 'bire karşı hepsi' (one-vs-rest) mantığıyla değerlendirilir."""
    cm = confusion_matrix(y_gercek, y_tahmin, labels=range(len(sinif_adlari)))
    toplam = cm.sum()
    satirlar = []
    for i, ad in enumerate(sinif_adlari):
        TP = cm[i, i]
        FN = cm[i, :].sum() - TP
        FP = cm[:, i].sum() - TP
        TN = toplam - TP - FN - FP
        duyarlilik = TP / (TP + FN) if TP + FN else 0.0          # Sensitivity / Recall
        secicilik = TN / (TN + FP) if TN + FP else 0.0            # Specificity
        kesinlik = TP / (TP + FP) if TP + FP else 0.0             # Precision
        f1 = 2 * kesinlik * duyarlilik / (kesinlik + duyarlilik) if kesinlik + duyarlilik else 0.0
        sinif_auc = roc_auc_score(y_gercek == i, y_olasilik[:, i])
        satirlar.append({
            "Sınıf": ad, "TP": int(TP), "FN": int(FN), "FP": int(FP), "TN": int(TN),
            "Sensitivity": duyarlilik, "Specificity": secicilik,
            "Precision": kesinlik, "F1": f1, "AUC": sinif_auc, "Örnek sayısı": int(TP + FN),
        })
    sinif_tablosu = pd.DataFrame(satirlar)

    # Genel skor: 4 sınıfın makro ortalaması (her sınıfa eşit ağırlık)
    ozet = {"Sensitivity": sinif_tablosu["Sensitivity"].mean(),
            "Specificity": sinif_tablosu["Specificity"].mean(),
            "F1": sinif_tablosu["F1"].mean(),
            "AUC": roc_auc_score(y_gercek, y_olasilik, multi_class="ovr", average="macro")}
    ozet["Accuracy"] = accuracy_score(y_gercek, y_tahmin)
    return cm, sinif_tablosu, ozet

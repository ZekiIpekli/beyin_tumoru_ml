"""
main.py - Projenin ana dosyası (bunu çalıştırıyoruz)
====================================================
Beyin Tümörü MR Görüntülerinin Makine Öğrenmesi (SVM) ile Sınıflandırılması
Veri seti: Kaggle - Brain Tumor MRI Dataset (Masoud Nickparvar)

Bu dosya diğer dosyalardaki adımları sırayla çağırır:
  1) veri.py          -> görüntüleri oku, ön işle, veri özetini göster
  2) oznitelik.py     -> her görüntüyü sayılara çevir (HOG + LBP + histogram)
  3) model.py         -> SVM modelini kur
  4) (burada)         -> çapraz doğrulama, eğitim (fit), test (predict)
  5) degerlendirme.py -> Accuracy, Sensitivity, Specificity, F1, AUC hesapla
  6) grafikler.py     -> confusion matrix, ROC eğrisi vb. çiz
  Sonuçlar sonuclar/ klasörüne kaydedilir.

Kullanım (Windows):
  py main.py                  # normal çalıştırma
  py main.py --kfold 0        # çapraz doğrulamayı atla (daha hızlı)
  py main.py --ayarla         # SVM için en iyi parametreleri ara
  py main.py --veri "yol"     # veri başka bir klasördeyse
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score

from ayarlar import (GORUNTU_BOYUTU, KFOLD, ONBELLEK_KLASORU, RASTGELE, SINIF_ADLARI_TR, SINIFLAR,
                     SONUC_KLASORU, VERI_KLASORU)
from degerlendirme import metrikleri_hesapla
from grafikler import (grafik_karisiklik_matrisi, grafik_ornek_goruntuler, grafik_roc_model,
                       grafik_sinif_dagilimi)
from model import model_olustur, svm_ayarla
from oznitelik import oznitelikleri_hesapla
from veri import veri_ozeti, veri_setini_yukle

warnings.filterwarnings("ignore", category=FutureWarning)  # yeni sklearn sürümlerindeki uyarıları gizle


def varsayilan_veri_yolu():
    """veri/ klasörünü (veya Kaggle Notebook'taki veri yolunu) otomatik bulur."""
    for aday in [Path(VERI_KLASORU), Path("data"), Path("/kaggle/input/brain-tumor-mri-dataset")]:
        if aday.exists():
            return aday
    return None


def main():
    p = argparse.ArgumentParser(description="Beyin tümörü MR sınıflandırma (klasik makine öğrenmesi)")
    p.add_argument("--veri", type=Path, default=varsayilan_veri_yolu(),
                   help="Training ve Testing klasörlerini içeren ana klasör")
    p.add_argument("--boyut", type=int, default=GORUNTU_BOYUTU, help="Görüntülerin yeniden boyutlandırılacağı kenar (px)")
    p.add_argument("--kfold", type=int, default=KFOLD, help="Çapraz doğrulama kat sayısı (0 = yapma)")
    p.add_argument("--ayarla", action="store_true", help="SVM için GridSearchCV ile parametre ara")
    p.add_argument("--cikti", type=Path, default=Path(SONUC_KLASORU), help="Sonuç klasörü")
    a = p.parse_args()

    if a.veri is None or not Path(a.veri).exists():
        raise SystemExit("Veri seti bulunamadı. --veri ile Training/Testing klasörlerini içeren yolu ver.")

    cikti = a.cikti
    cikti.mkdir(parents=True, exist_ok=True)
    baslangic = time.time()

    # --- 1) Veri ---------------------------------------------------------
    X_egitim_img, y_egitim, X_test_img, y_test = veri_setini_yukle(Path(a.veri), a.boyut, Path(ONBELLEK_KLASORU))
    sinif_adlari = [SINIF_ADLARI_TR[s] for s in SINIFLAR]
    veri_ozeti(y_egitim, y_test, sinif_adlari, a.boyut, cikti)
    grafik_ornek_goruntuler(X_egitim_img, y_egitim, sinif_adlari, cikti)
    grafik_sinif_dagilimi(y_egitim, y_test, sinif_adlari, cikti)

    # --- 2) Öznitelikler ---------------------------------------------------
    t = time.time()
    print("-> Öznitelikler çıkarılıyor (HOG + LBP + histogram)...")
    X_egitim = oznitelikleri_hesapla(X_egitim_img)
    X_test = oznitelikleri_hesapla(X_test_img)
    print(f"   Öznitelik vektörü boyutu: {X_egitim.shape[1]}  ({time.time() - t:.1f} sn)")

    # --- 3) Model -----------------------------------------------------------
    model_adi = "SVM (RBF)"
    model = model_olustur()
    ayarlar = {"siniflar": sinif_adlari, "model": model_adi, "boyut": a.boyut, "kfold": a.kfold,
               "oznitelik_boyutu": int(X_egitim.shape[1])}
    if a.ayarla and a.kfold >= 2:
        model, en_iyi_param = svm_ayarla(model, X_egitim, y_egitim, a.kfold)
        ayarlar["svm_en_iyi_parametreler"] = en_iyi_param

    print(f"\n=== {model_adi} ===")
    satir = {"Model": model_adi}

    # --- 4) Çapraz doğrulama (sadece eğitim seti üzerinde) --------------------
    if a.kfold >= 2:
        t = time.time()
        cv = StratifiedKFold(a.kfold, shuffle=True, random_state=RASTGELE)
        cv_model = clone(model).set_params(model__probability=False)  # CV'de olasılık gerekmez, hızlanır
        skorlar = cross_val_score(cv_model, X_egitim, y_egitim, cv=cv, scoring="accuracy", n_jobs=-1)
        satir["CV Accuracy (ort)"] = skorlar.mean()
        satir["CV Accuracy (std)"] = skorlar.std()
        print(f"   {a.kfold}-katlı CV doğruluk: {skorlar.mean():.4f} ± {skorlar.std():.4f} "
              f"({time.time() - t:.1f} sn)")

    # --- 5) Eğitim ve test ----------------------------------------------------
    t = time.time()
    model.fit(X_egitim, y_egitim)                 # model eğitim görüntülerinden öğreniyor
    satir["Eğitim süresi (sn)"] = time.time() - t
    y_tahmin = model.predict(X_test)              # hiç görmediği test görüntülerini tahmin ediyor
    y_olasilik = model.predict_proba(X_test)      # her sınıf için olasılık (ROC için)

    # --- 6) Değerlendirme ve kayıt -------------------------------------------
    cm, sinif_tablosu, ozet = metrikleri_hesapla(y_test, y_tahmin, y_olasilik, sinif_adlari)
    satir.update(ozet)

    sutunlar = ["Model", "CV Accuracy (ort)", "CV Accuracy (std)", "Accuracy", "Sensitivity",
                "Specificity", "F1", "AUC", "Eğitim süresi (sn)"]
    ozet_tablosu = pd.DataFrame([satir])
    ozet_tablosu = ozet_tablosu[[c for c in sutunlar if c in ozet_tablosu.columns]]
    ozet_tablosu.round(4).to_csv(cikti / "ozet_tablo.csv", index=False, encoding="utf-8-sig")
    sinif_tablosu.round(4).to_csv(cikti / "sinif_bazli_sonuclar.csv", index=False, encoding="utf-8-sig")
    (cikti / "siniflandirma_raporu.txt").write_text(
        classification_report(y_test, y_tahmin, target_names=sinif_adlari, digits=4), encoding="utf-8")
    grafik_karisiklik_matrisi(cm, sinif_adlari, model_adi, cikti)
    grafik_roc_model(y_test, y_olasilik, sinif_adlari, model_adi, cikti)

    joblib.dump({"model": model, "siniflar": sinif_adlari, "boyut": a.boyut}, cikti / "model.joblib")
    (cikti / "ayarlar.json").write_text(json.dumps(ayarlar, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ SONUÇ (TEST SETİ) ================")
    print(ozet_tablosu.round(4).to_string(index=False))
    print("\n---------------- Sınıf bazında ----------------")
    print(sinif_tablosu[["Sınıf", "Sensitivity", "Specificity", "Precision", "F1", "AUC", "Örnek sayısı"]]
          .round(4).to_string(index=False))
    print(f"\nTüm çıktılar: {cikti.resolve()}  (toplam {time.time() - baslangic:.0f} sn)")

if __name__ == "__main__":
    main()

"""
model.py - 3. ADIM: Makine öğrenmesi modeli
===========================================
Kullanılan model: SVM (Destek Vektör Makinesi), RBF çekirdekli.
SVM, sınıfların arasına olabildiğince geniş bir sınır çizer;
yeni görüntü sınırın hangi tarafına düşerse o sınıfa atanır.
"""

from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ayarlar import RASTGELE


def model_olustur():
    """Kullanılan model: SVM (Destek Vektör Makinesi), RBF çekirdekli.
    Model 3 adımlık bir boru hattıdır (Pipeline):
      1) StandardScaler: her özniteliği ortalama 0, std 1 yapar (SVM ölçeğe çok duyarlıdır)
      2) PCA: öznitelik sayısını, varyansın %95'ini koruyacak şekilde azaltır (hız + gürültü azaltma)
      3) SVC: sınıflar arasına en geniş sınırı çizen sınıflandırıcı
         - kernel="rbf": sınır düz değil, eğri olabilir
         - C=10: hatalara ne kadar sert davranılacağı
         - probability=True: ROC eğrisi için olasılık üretir"""
    return Pipeline([
        ("olcekle", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=RASTGELE)),
        ("model", SVC(kernel="rbf", C=10, gamma="scale", probability=True,
                      class_weight="balanced", random_state=RASTGELE)),
    ])


def svm_ayarla(model, X, y, kfold):
    """SVM'in C ve gamma parametrelerini eğitim seti üzerinde çapraz doğrulamayla seçer."""
    print("-> SVM hiperparametre araması (GridSearchCV)...")
    arama_modeli = clone(model).set_params(model__probability=False)
    izgara = {"model__C": [1, 10, 50], "model__gamma": ["scale", 0.001]}
    arama = GridSearchCV(arama_modeli, izgara, scoring="accuracy", n_jobs=-1,
                         cv=StratifiedKFold(kfold, shuffle=True, random_state=RASTGELE))
    arama.fit(X, y)
    print(f"   En iyi parametreler: {arama.best_params_} (CV doğruluk: {arama.best_score_:.4f})")
    return model.set_params(**arama.best_params_), arama.best_params_

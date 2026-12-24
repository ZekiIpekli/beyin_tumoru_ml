"""
grafikler.py - 5. ADIM: Grafikler
=================================
Rapora konacak tüm grafikleri çizer ve sonuclar/ klasörüne PNG olarak kaydeder:
  - sinif_dagilimi.png   : her sınıfta kaç görüntü var
  - ornek_goruntuler.png : ön işleme sonrası örnek MR'lar
  - confusion_matrix.png : hangi sınıf hangisiyle karıştırıldı
  - roc_egrisi.png       : her sınıf için ROC eğrisi ve AUC değeri
"""

import matplotlib

matplotlib.use("Agg")  # ekran olmadan da grafik kaydedebilmek için
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve

from ayarlar import IKINCIL, IZGARA, RASTGELE, RENKLER, YAZI

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.edgecolor": IKINCIL,
    "axes.labelcolor": YAZI,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": IKINCIL,
    "ytick.color": IKINCIL,
    "legend.frameon": False,
})


def grafik_sinif_dagilimi(y_egitim, y_test, sinif_adlari, klasor):
    x = np.arange(len(sinif_adlari))
    g = 0.38
    egitim = np.bincount(y_egitim, minlength=len(sinif_adlari))
    test = np.bincount(y_test, minlength=len(sinif_adlari))
    fig, ax = plt.subplots(figsize=(7, 4))
    b1 = ax.bar(x - g / 2 - 0.01, egitim, g, color=RENKLER[0], label="Eğitim")
    b2 = ax.bar(x + g / 2 + 0.01, test, g, color=RENKLER[1], label="Test")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), str(int(b.get_height())),
                ha="center", va="bottom", fontsize=8, color=YAZI)
    ax.set_xticks(x, sinif_adlari)
    ax.set_ylabel("Görüntü sayısı")
    ax.set_title("Veri setindeki sınıf dağılımı")
    ax.yaxis.grid(True, color=IZGARA)
    ax.set_axisbelow(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(klasor / "sinif_dagilimi.png")
    plt.close(fig)


def grafik_ornek_goruntuler(X, y, sinif_adlari, klasor, adet=4):
    rng = np.random.default_rng(RASTGELE)
    fig, eksenler = plt.subplots(len(sinif_adlari), adet, figsize=(adet * 1.8, len(sinif_adlari) * 1.9))
    for i, ad in enumerate(sinif_adlari):
        secilen = rng.choice(np.where(y == i)[0], size=adet, replace=False)
        for j, idx in enumerate(secilen):
            ax = eksenler[i, j]
            ax.imshow(X[idx], cmap="gray")
            ax.axis("off")
            if j == 0:
                ax.set_title(ad, loc="left", fontsize=9)
    fig.suptitle("Ön işleme sonrası örnek görüntüler", fontweight="bold")
    fig.tight_layout()
    fig.savefig(klasor / "ornek_goruntuler.png")
    plt.close(fig)


def grafik_karisiklik_matrisi(cm, sinif_adlari, model_adi, klasor):
    yuzde = cm / cm.sum(axis=1, keepdims=True) * 100
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(yuzde, cmap="Blues", vmin=0, vmax=100)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            renk = "white" if yuzde[i, j] > 55 else YAZI
            ax.text(j, i, f"{cm[i, j]}\n%{yuzde[i, j]:.1f}", ha="center", va="center",
                    color=renk, fontsize=9)
    ax.set_xticks(range(len(sinif_adlari)), sinif_adlari, rotation=20)
    ax.set_yticks(range(len(sinif_adlari)), sinif_adlari)
    ax.set_xlabel("Tahmin edilen sınıf")
    ax.set_ylabel("Gerçek sınıf")
    ax.set_title(f"Confusion Matrix - {model_adi}")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Satır yüzdesi (%)")
    fig.tight_layout()
    fig.savefig(klasor / "confusion_matrix.png")
    plt.close(fig)


def roc_eksenini_hazirla(ax, baslik):
    ax.plot([0, 1], [0, 1], linestyle="--", color=IKINCIL, linewidth=1, label="Rastgele tahmin (AUC = 0.5)")
    ax.set_xlim(-0.01, 1.0)
    ax.set_ylim(0.0, 1.01)
    ax.set_xlabel("Yanlış pozitif oranı (1 - Specificity)")
    ax.set_ylabel("Doğru pozitif oranı (Sensitivity)")
    ax.set_title(baslik)
    ax.grid(True, color=IZGARA)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=8)


def grafik_roc_model(y_gercek, y_olasilik, sinif_adlari, model_adi, klasor):
    fig, ax = plt.subplots(figsize=(5.6, 5))
    for i, ad in enumerate(sinif_adlari):
        fpr, tpr, _ = roc_curve(y_gercek == i, y_olasilik[:, i])
        ax.plot(fpr, tpr, color=RENKLER[i], linewidth=2, label=f"{ad} (AUC = {auc(fpr, tpr):.3f})")
    roc_eksenini_hazirla(ax, f"ROC Eğrisi - {model_adi}")
    fig.tight_layout()
    fig.savefig(klasor / "roc_egrisi.png")
    plt.close(fig)

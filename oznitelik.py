"""
oznitelik.py - 2. ADIM: Öznitelik (feature) çıkarma
===================================================
Makine öğrenmesi modeli resmi doğrudan anlayamaz, sayı ister.
Bu dosya her MR görüntüsünü yaklaşık 1800 sayılık bir vektöre çevirir:
  - HOG       -> şekil / kenar bilgisi (tümörün sınırları)
  - LBP       -> doku bilgisi (pürüzlü mü, düzgün mü)
  - Histogram -> parlaklık dağılımı
"""

import joblib
import numpy as np


def hog_hesapla(img: np.ndarray, yon_sayisi: int = 9, hucre: int = 16, blok: int = 2) -> np.ndarray:
    """HOG (Histogram of Oriented Gradients) - sadece NumPy ile.
    1) Her pikselde parlaklığın hangi yönde, ne kadar hızlı değiştiğini (gradyan) bulur.
    2) Görüntüyü 16x16'lık hücrelere böler; her hücrede kenar yönlerinin histogramını çıkarır (9 yön).
    3) 2x2 hücrelik bloklarda normalize eder (ışık farklarından etkilenmemek için)."""
    g = img.astype(np.float32)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    buyukluk = np.hypot(gx, gy)
    aci = np.rad2deg(np.arctan2(gy, gx)) % 180  # yön (0-180 derece)

    hy, hx = img.shape[0] // hucre, img.shape[1] // hucre
    bin_idx = np.minimum((aci / (180 / yon_sayisi)).astype(int), yon_sayisi - 1)
    hucreler = np.zeros((hy, hx, yon_sayisi), dtype=np.float32)
    for b in range(yon_sayisi):
        m = np.where(bin_idx == b, buyukluk, 0)[: hy * hucre, : hx * hucre]
        hucreler[:, :, b] = m.reshape(hy, hucre, hx, hucre).sum(axis=(1, 3))

    bloklar = []
    for i in range(hy - blok + 1):
        for j in range(hx - blok + 1):
            v = hucreler[i:i + blok, j:j + blok].ravel()
            v = v / np.sqrt(np.sum(v ** 2) + 1e-5)
            v = np.minimum(v, 0.2)                      # L2-Hys: büyük değerleri kırp
            v = v / np.sqrt(np.sum(v ** 2) + 1e-5)
            bloklar.append(v)
    return np.concatenate(bloklar)


def lbp_histogrami(img: np.ndarray) -> np.ndarray:
    """LBP (Local Binary Pattern) - sadece NumPy ile.
    Her pikseli 8 komşusuyla kıyaslar: komşu daha parlaksa 1, değilse 0 -> 8 bitlik desen.
    'Uniform' desenler (en fazla 2 geçiş) 0-8 arası, diğerleri 9 numaralı kutuya gider.
    Sonuçta 10 kutuluk bir doku histogramı elde edilir."""
    g = img.astype(np.int16)
    merkez = g[1:-1, 1:-1]
    komsular = [g[:-2, :-2], g[:-2, 1:-1], g[:-2, 2:], g[1:-1, 2:],
                g[2:, 2:], g[2:, 1:-1], g[2:, :-2], g[1:-1, :-2]]
    bitler = np.stack([(k >= merkez) for k in komsular]).astype(np.int8)  # 8 x H x W
    gecis = np.abs(bitler - np.roll(bitler, 1, axis=0)).sum(axis=0)
    birler = bitler.sum(axis=0)
    desen = np.where(gecis <= 2, birler, 9)
    hist = np.bincount(desen.ravel(), minlength=10).astype(np.float32)
    return hist / hist.sum()


def oznitelik_cikar(img: np.ndarray) -> np.ndarray:
    """Tek bir görüntüden sayısal öznitelik vektörü çıkarır.

    - HOG: kenar ve şekil bilgisi (tümörün sınırları, biçimi)
    - LBP histogramı: doku bilgisi (dokunun pürüzlü / düzgün olması)
    - Yoğunluk histogramı: parlaklık dağılımı (tümör bölgeleri MR'da farklı parlaklıkta görünür)
    """
    yogunluk_hist, _ = np.histogram(img, bins=32, range=(0, 256), density=True)
    return np.concatenate([hog_hesapla(img), lbp_histogrami(img), yogunluk_hist * 100]).astype(np.float32)


def oznitelikleri_hesapla(goruntuler: np.ndarray) -> np.ndarray:
    return np.stack(
        joblib.Parallel(n_jobs=-1)(joblib.delayed(oznitelik_cikar)(g) for g in goruntuler)
    )

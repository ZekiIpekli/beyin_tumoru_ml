"""
veri.py - 1. ADIM: Veriyi okuma ve ön işleme
============================================
- veri/Training ve veri/Testing klasörlerindeki MR görüntülerini okur
- Görüntünün sınıfını (etiketini) bulunduğu klasörün adından anlar
- Ön işleme: gri tonlama -> siyah kenarları kırpma -> 128x128'e küçültme
- Okunan veriyi onbellek/ klasörüne kaydeder (sonraki çalıştırmalar hızlı olsun diye)
- Her sınıfta kaç görüntü olduğunu gösteren veri özetini çıkarır
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ayarlar import SINIFLAR, UZANTILAR


def klasor_bul(ana_klasor: Path, aday_adlar):
    """'Training' / 'training' gibi büyük-küçük harf farklarını tolere eder."""
    for alt in ana_klasor.iterdir():
        if alt.is_dir() and alt.name.lower() in aday_adlar:
            return alt
    raise FileNotFoundError(
        f"{ana_klasor} içinde {aday_adlar} klasörü bulunamadı. "
        "Veri setinin 'Training' ve 'Testing' klasörlerini içeren yolu verdiğinden emin ol."
    )


def beyin_bolgesini_kirp(goruntu: np.ndarray, esik: int = 20, pay: int = 5) -> np.ndarray:
    """MR görüntüsünün etrafındaki siyah boşluğu atar, sadece beyin bölgesini bırakır.
    Görüntülerin boyutu ve kenar boşlukları farklı olduğu için bu adım modeli tutarlı yapar."""
    maske = goruntu > esik
    if not maske.any():
        return goruntu
    satirlar = np.where(maske.any(axis=1))[0]
    sutunlar = np.where(maske.any(axis=0))[0]
    y1, y2 = max(satirlar[0] - pay, 0), min(satirlar[-1] + pay, goruntu.shape[0] - 1)
    x1, x2 = max(sutunlar[0] - pay, 0), min(sutunlar[-1] + pay, goruntu.shape[1] - 1)
    return goruntu[y1:y2 + 1, x1:x2 + 1]


def goruntu_oku(yol: Path, boyut: int) -> np.ndarray:
    """Görüntüyü gri tonlamalı okur, kırpar ve boyut x boyut'a getirir."""
    img = np.array(Image.open(yol).convert("L"))
    img = beyin_bolgesini_kirp(img)
    img = Image.fromarray(img).resize((boyut, boyut), Image.BILINEAR)
    return np.array(img, dtype=np.uint8)


def klasoru_oku(klasor: Path, boyut: int):
    """Bir bölümdeki (Training veya Testing) tüm görüntüleri ve etiketlerini okur."""
    goruntuler, etiketler = [], []
    for etiket, sinif in enumerate(SINIFLAR):
        sinif_klasoru = klasor_bul(klasor, {sinif})
        dosyalar = sorted(p for p in sinif_klasoru.iterdir() if p.suffix.lower() in UZANTILAR)
        for d in dosyalar:
            goruntuler.append(goruntu_oku(d, boyut))
            etiketler.append(etiket)
        print(f"   {klasor.name:<9} | {sinif:<11}: {len(dosyalar)} görüntü")
    return np.stack(goruntuler), np.array(etiketler)


def veri_setini_yukle(veri_yolu: Path, boyut: int, onbellek: Path):
    """Training ve Testing klasörlerini okur. İlk okumadan sonra .npz önbelleğe kaydeder,
    sonraki çalıştırmalarda saniyeler içinde yükler."""
    onbellek.mkdir(parents=True, exist_ok=True)
    dosya = onbellek / f"veri_{boyut}px.npz"
    if dosya.exists():
        print(f"-> Önbellekten yükleniyor: {dosya}")
        v = np.load(dosya)
        return v["X_egitim"], v["y_egitim"], v["X_test"], v["y_test"]

    print("-> Görüntüler okunuyor (ilk sefer biraz sürebilir)...")
    X_egitim, y_egitim = klasoru_oku(klasor_bul(veri_yolu, {"training", "train"}), boyut)
    X_test, y_test = klasoru_oku(klasor_bul(veri_yolu, {"testing", "test"}), boyut)
    np.savez_compressed(dosya, X_egitim=X_egitim, y_egitim=y_egitim, X_test=X_test, y_test=y_test)
    return X_egitim, y_egitim, X_test, y_test


def veri_ozeti(y_egitim, y_test, sinif_adlari, boyut, klasor):
    """Hangi sınıfta kaç görüntü olduğunu terminale yazar ve veri_ozeti.csv olarak kaydeder."""
    egitim = np.bincount(y_egitim, minlength=len(sinif_adlari))
    test = np.bincount(y_test, minlength=len(sinif_adlari))
    tablo = pd.DataFrame({
        "Sınıf": sinif_adlari,
        "Klasör adı": SINIFLAR,
        "Eğitim": egitim,
        "Test": test,
        "Toplam": egitim + test,
    })
    tablo["Eğitimdeki oranı (%)"] = (tablo["Eğitim"] / egitim.sum() * 100).round(1)
    tablo.loc[len(tablo)] = ["TOPLAM", "-", egitim.sum(), test.sum(), egitim.sum() + test.sum(), 100.0]
    tablo.to_csv(klasor / "veri_ozeti.csv", index=False, encoding="utf-8-sig")

    toplam = egitim.sum() + test.sum()
    print("\n==================== VERİ ÖZETİ ====================")
    print(tablo.to_string(index=False))
    print(f"\nEğitim / test oranı : %{egitim.sum() / toplam * 100:.1f} / %{test.sum() / toplam * 100:.1f}")
    print(f"Sınıf sayısı        : {len(sinif_adlari)}")
    print(f"Görüntü boyutu      : {boyut} x {boyut} piksel, gri tonlamalı")
    print("====================================================")

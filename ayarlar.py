"""
ayarlar.py - Projenin sabit ayarları
====================================
Tüm dosyaların ortak kullandığı değerler burada durur.
Bir ayarı değiştirmek istersen (ör. sınıf eklemek) sadece bu dosyaya bakman yeterli.
"""

RASTGELE = 42  # sonuçların her çalıştırmada aynı çıkması için sabit tohum
SINIFLAR = ["glioma", "meningioma", "notumor", "pituitary"]  # klasör adları
SINIF_ADLARI_TR = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "Tümör yok",
    "pituitary": "Hipofiz",
}
UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Grafik renkleri (renk körlüğüne uygun, sırası sabit)
RENKLER = ["#257de0", "#f47230", "#00b894", "#f2a600"]
YAZI = "#191919"
IKINCIL = "#666666"
IZGARA = "#e6e6e6"

# Varsayılan değerler (main.py'de komut satırından değiştirilebilir)
GORUNTU_BOYUTU = 128          # görüntüler 128 x 128 piksele getirilir
KFOLD = 5                     # çapraz doğrulama kat sayısı
VERI_KLASORU = "veri"         # Training ve Testing klasörlerinin bulunduğu yer
ONBELLEK_KLASORU = "onbellek" # okunmuş görüntülerin hızlı yükleme için saklandığı yer
SONUC_KLASORU = "sonuclar"    # grafik ve tabloların kaydedildiği yer

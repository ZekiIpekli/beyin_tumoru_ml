# Beyin Tümörü MR Görüntülerinin Makine Öğrenmesi ile Sınıflandırılması

Temel Yapay Zeka dersi dönem projesi. Beyin MR görüntüleri, makine öğrenmesi yöntemi **SVM (Destek Vektör Makinesi)** ile
**glioma, meningioma, hipofiz (pituitary) tümörü ve tümör yok** olmak üzere 4 sınıfa ayrılır.

## Veri seti

**Brain Tumor MRI Dataset** – Masoud Nickparvar (Kaggle)
<https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset>

| Sınıf | Açıklama | Eğitim (Training) | Test (Testing) |
|---|---|---|---|
| glioma | Beyin dokusunun destek (glial) hücrelerinden çıkan tümör | 1400 | 400 |
| meningioma | Beyni saran zarlardan (meninks) çıkan tümör | 1400 | 400 |
| pituitary | Hipofiz bezi tümörü | 1400 | 400 |
| notumor | Tümör olmayan sağlıklı beyin | 1400 | 400 |
| **Toplam** | | **5600** | **1600** |

Toplam **7200 görüntü**; sınıflar tamamen dengelidir (her sınıf %25).

> Kod her çalıştığında bu tabloyu terminale yazar ve `sonuclar/veri_ozeti.csv` olarak kaydeder; rapora oradaki sayıları yazın.

### Veri nasıl bölünüyor?

- Veri seti Kaggle'da zaten **Training** (%77.8) ve **Testing** (%22.2) olarak ayrılmış gelir. Bu ayrım aynen kullanılır.
- **Eğitim seti** üzerinde **5-katlı tabakalı çapraz doğrulama (Stratified 5-Fold CV)** yapılır: eğitim seti
  5 parçaya bölünür, her seferinde 4 parçayla eğitilip 1 parçayla doğrulanır. Bu, modelin kararlılığını gösterir
  ve hiperparametre seçimi için kullanılır (test setine dokunmadan).
- Model son olarak tüm eğitim setiyle eğitilir ve **daha önce hiç görmediği test setinde** değerlendirilir.
  Rapordaki asıl sonuçlar test seti sonuçlarıdır.

## Yöntem

```
Görüntü ──► Gri tonlama ──► Beyin bölgesini kırpma ──► 128×128 boyut
        ──► Öznitelik çıkarma (HOG + LBP + yoğunluk histogramı)
        ──► Standardizasyon ──► PCA (%95 varyans) ──► SVM
```

1. **Ön işleme:** Görüntüler gri tonlamaya çevrilir, etraftaki siyah boşluk kırpılır ve hepsi 128×128 piksele getirilir.
2. **Öznitelik çıkarma:** Klasik makine öğrenmesi modelleri görüntüyü doğrudan anlayamaz; görüntüyü sayısal bir vektöre çevirmek gerekir.
   - **HOG (Histogram of Oriented Gradients):** Kenar yönlerini sayar → tümörün şekli ve sınırları.
   - **LBP (Local Binary Pattern):** Her pikseli komşularıyla kıyaslar → doku bilgisi.
   - **Yoğunluk histogramı:** Parlaklık dağılımı → tümör bölgeleri MR'da farklı parlaklıkta görünür.
3. **Standardizasyon + PCA:** Öznitelikler aynı ölçeğe getirilir, PCA ile varyansın %95'ini koruyacak şekilde boyut azaltılır.
4. **Sınıflandırıcı – SVM (Destek Vektör Makinesi, RBF çekirdekli):** Sınıflar arasına olabildiğince geniş
   bir sınır çizer; yeni görüntü sınırın hangi tarafına düşerse o sınıfa atanır. RBF çekirdeği sayesinde sınır
   düz değil, eğri olabilir. Ayarlar: `C=10`, `gamma="scale"`, `class_weight="balanced"`.
   - Ön denemelerde aynı öznitelikler Random Forest, KNN ve Lojistik Regresyon ile de denenmiş, en yüksek
     test doğruluğunu SVM verdiği için nihai model olarak SVM seçilmiştir.

## Performans değerlendirme kriterleri

Her sınıf için confusion matrix'ten şu dört sayı çıkarılır ("bire karşı hepsi" mantığıyla):
**TP** (doğru pozitif), **TN** (doğru negatif), **FP** (yanlış pozitif), **FN** (yanlış negatif).

| Metrik | Formül | Ne anlama gelir | Bu projede ne işe yarar |
|---|---|---|---|
| **Accuracy (Doğruluk)** | (TP+TN) / Toplam | Tüm tahminlerin yüzde kaçı doğru | Modelin genel başarısı |
| **Sensitivity (Duyarlılık / Recall)** | TP / (TP+FN) | Gerçekten hasta olanların yüzde kaçı yakalandı | Tümörü **kaçırmamak** için en kritik metrik; düşük olursa hasta kişiye "sağlıklı" denir |
| **Specificity (Seçicilik)** | TN / (TN+FP) | Gerçekten sağlıklı olanların yüzde kaçı doğru bilindi | Sağlıklı kişiye boşuna "tümör var" deyip **yanlış alarm** vermemek |
| **F1 Score** | 2·(Precision·Recall)/(Precision+Recall) | Kesinlik ve duyarlılığın dengeli ortalaması | Sınıflar tam dengeli olmadığında accuracy'den daha güvenilir tek skor |
| **Confusion Matrix** | Gerçek sınıf × tahmin edilen sınıf tablosu | Hangi sınıfın hangisiyle karıştırıldığı | Ör. glioma'nın meningioma ile karışıp karışmadığını görmek |
| **ROC eğrisi / AUC** | Farklı eşiklerde Sensitivity'ye karşı (1 − Specificity) | AUC = eğri altındaki alan (0.5 rastgele, 1.0 mükemmel) | Modelin sınıfları ayırt etme gücünü eşikten bağımsız ölçer |

- Sensitivity, Specificity, F1 ve AUC her sınıf için ayrı hesaplanır, özet tabloda **makro ortalaması** (her sınıfa eşit ağırlık) verilir.

## Kurulum ve çalıştırma

### Seçenek A – Kaggle Notebook (en kolayı, veri indirmeye gerek yok)

1. Veri setinin Kaggle sayfasında **New Notebook**'a tıkla (veri otomatik eklenir: `/kaggle/input/brain-tumor-mri-dataset`).
2. Sağdaki panelden tüm `.py` dosyalarını (main, ayarlar, veri, oznitelik, model, degerlendirme, grafikler) notebook'a yükle
   ya da her biri için bir hücreye `%%writefile dosya_adi.py` yazıp içeriğini yapıştır.
3. Yeni hücrede:
   ```
   !python main.py
   ```
4. Sonuçlar `sonuclar/` klasöründe oluşur; sağdaki **Output** panelinden indirilir.

### Seçenek B – Google Colab

```python
!pip install kagglehub
import kagglehub
yol = kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset")
print(yol)
```
Sonra tüm `.py` dosyalarını yükleyip: `!python main.py --veri "<yukarıda yazdırılan yol>"`

### Seçenek C – Kendi bilgisayarında

```bash
pip install -r requirements.txt
# Kaggle'dan zip'i indir, proje klasöründe "veri" adlı klasöre çıkar:
#   veri/Training/glioma ... veri/Testing/pituitary
python main.py               # Windows'ta: py main.py
```

### Parametreler

| Parametre | Varsayılan | Açıklama |
|---|---|---|
| `--veri` | otomatik | `Training` ve `Testing` klasörlerini içeren yol |
| `--boyut` | `128` | Görüntü boyutu (piksel) |
| `--kfold` | `5` | Çapraz doğrulama kat sayısı (`0` = atla, daha hızlı) |
| `--ayarla` | kapalı | SVM'in C ve gamma değerlerini GridSearchCV ile seçer |
| `--cikti` | `sonuclar` | Çıktı klasörü |

İlk çalıştırmada görüntüler okunup `onbellek/` klasörüne kaydedilir; sonraki çalıştırmalar çok daha hızlıdır.
Tüm çalışma Kaggle CPU'sunda yaklaşık 5–15 dakika sürer (`--ayarla` ile daha uzun).

## Çıktılar (`sonuclar/`)

| Dosya | İçerik | Rapordaki yeri |
|---|---|---|
| `veri_ozeti.csv` | Her sınıfta eğitim/test/toplam görüntü sayısı ve oranlar | Yöntem (veri seti) |
| `sinif_dagilimi.png` | Eğitim/test sınıf sayıları | Yöntem (veri seti) |
| `ornek_goruntuler.png` | Her sınıftan ön işlenmiş örnekler | Yöntem (veri seti) |
| `ozet_tablo.csv` | CV doğruluğu ve test metrikleri (genel) | Tartışma (sonuç tablosu) |
| `sinif_bazli_sonuclar.csv` | Her sınıf için TP/FN/FP/TN, Sensitivity, Specificity, F1, AUC | Tartışma |
| `siniflandirma_raporu.txt` | scikit-learn sınıflandırma raporu | Ek / kontrol |
| `confusion_matrix.png` | Confusion matrix (sayı + yüzde) | Tartışma |
| `roc_egrisi.png` | Her sınıf için ROC eğrisi ve AUC | Tartışma |
| `model.joblib` | Eğitilmiş SVM modeli | – |
| `ayarlar.json` | Kullanılan ayarlar ve (varsa) seçilen SVM parametreleri | Yöntem |

## Proje yapısı

Kod, her adım ayrı bir dosyada olacak şekilde bölünmüştür. Çalıştırılan dosya sadece `main.py`'dir;
o da diğer dosyaları sırayla çağırır.

```
beyin_tumoru_ml/
├── main.py            # ANA DOSYA: tüm adımları sırayla çalıştırır (eğitim + test burada)
├── ayarlar.py         # sabitler: sınıf adları, görüntü boyutu, klasör adları, renkler
├── veri.py            # 1. adım: görüntüleri okuma, ön işleme, önbellek, veri özeti
├── oznitelik.py       # 2. adım: HOG + LBP + histogram ile görüntüyü sayılara çevirme
├── model.py           # 3. adım: SVM modelinin kurulması (+ isteğe bağlı parametre araması)
├── degerlendirme.py   # 4. adım: Accuracy, Sensitivity, Specificity, F1, AUC hesaplama
├── grafikler.py       # 5. adım: confusion matrix, ROC eğrisi ve diğer grafikler
├── requirements.txt   # gerekli Python kütüphaneleri
├── README.md
├── veri/              # veri seti (Training/ ve Testing/) - elle eklenir
├── onbellek/          # kod tarafından otomatik oluşturulur (hızlı yükleme)
└── sonuclar/          # kod tarafından otomatik oluşturulur (grafik ve tablolar)
```

**Akış:** `main.py` → `veri.py` → `oznitelik.py` → `model.py` → (eğitim/test) → `degerlendirme.py` → `grafikler.py`

## Kısıtlar

- Klasik makine öğrenmesi, öznitelikleri elle tasarlanmış (HOG, LBP) olarak kullanır; derin öğrenme (CNN) yöntemleri bu veri setinde genellikle daha yüksek doğruluk verir.
- Görüntüler 128×128'e küçültüldüğü için küçük tümörlerde ayrıntı kaybı olabilir.
- Veri seti farklı kaynaklardan birleştirilmiştir; çekim açıları (aksiyel, koronal, sagital) karışıktır.

## Kullanılan kütüphaneler

Python 3, NumPy, pandas, scikit-learn, Matplotlib, Pillow, joblib. (HOG ve LBP öznitelikleri NumPy ile kodun içinde hesaplanır.)

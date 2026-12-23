# Karar ağaçları ve topluluk öğrenmesi ile kalp hastalığı sınıflandırması

Bu depo, *Karar Ağaçları ve Topluluk Öğrenmesi ile Kalp Hastalığı Sınıflandırması* kitap bölümünün deney kodunu içerir.

Yazarlar: Sefer Yazır, Deniz Tanır (Karabük Üniversitesi)

## Çalıştırma

1. `heart-disease.csv` dosyasını [Kaggle](https://www.kaggle.com/datasets/hartman/heart-disease-uci) sayfasından indirip bu klasöre koyun.
2. `pip install -r requirements.txt`
3. `python kalp_hastaligi_deneyleri.py heart-disease.csv`

Tablolar ve şekiller `ciktilar/` klasörüne yazılır.

## Sınıf kodları

Kaggle dosyasında hedef değişken, özgün UCI verisine göre ters kodlanmıştır: `target = 0` kalp hastalığı **var**, `target = 1` kalp hastalığı **yok**. Kesinlik ve duyarlılık, hastalık sınıfı (0) pozitif alınarak hesaplanır.

## Veri kaynağı

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart disease* [Veri seti]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X

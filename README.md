# Karar ağaçları ve topluluk öğrenmesi ile kalp hastalığı sınıflandırması

Bu depo, *Karar Ağaçları ve Topluluk Öğrenmesi ile Kalp Hastalığı Sınıflandırması* kitap bölümünün deney kodunu içerir.

Yazarlar: Sefer Yazır, Deniz Tanır (Karabük Üniversitesi)

## Çalıştırma

1. `heart-disease.csv` dosyasını [Kaggle](https://www.kaggle.com/datasets/hartman/heart-disease-uci) sayfasından indirip bu klasöre koyun.
2. `pip install -r requirements.txt`
3. `python kalp_hastaligi_deneyleri.py heart-disease.csv`

Tablolar ve şekiller `ciktilar/` klasörüne yazılır.

## SPSS Modeler analizi

`spss_modeler/` klasörü, bölüm 6.9'daki C&R Tree analizini içerir (IBM SPSS Modeler 18; Gini, derinlik 4, budama yok).

1. `python spss_modeler/veri_hazirla.py heart-disease.csv` komutuyla `veri.csv` dosyasını üretin.
2. Dosyayı `C:/Kalp_Karar_Agaci/` klasörüne koyun ya da akıştaki kaynak düğümünde yolu değiştirin.
3. `Kalp_Karar_Agaci.str` akışını Modeler'da açıp çalıştırın.

Beklenen sonuç `analiz_sonucu.txt` dosyasındadır.

İki ağacın karşılaştırması (Tablo 8, McNemar testi, ROC-AUC farkının güven aralığı) için `python spss_modeler/karsilastirma.py veri.csv` komutunu çalıştırın. Betik SPSS modelini yeniden eğitmez; akıştaki ağacın kurallarını kullanır.

## Sınıf kodları

Kaggle dosyasında hedef değişken, özgün UCI verisine göre ters kodlanmıştır: `target = 0` kalp hastalığı **var**, `target = 1` kalp hastalığı **yok**. Kesinlik ve duyarlılık, hastalık sınıfı (0) pozitif alınarak hesaplanır.

## Veri kaynağı

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart disease* [Veri seti]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X

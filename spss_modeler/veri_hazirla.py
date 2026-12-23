"""SPSS Modeler akışının okuduğu veri.csv dosyasını üretir.

Kullanım: python veri_hazirla.py heart-disease.csv
Üretilen veri.csv, akışta tanımlı C:/Kalp_Karar_Agaci/ klasörüne konmalıdır.

hastalik: 1 = kalp hastalığı var, 0 = yok (Kaggle'daki target değişkeninin tersi)
bolme:    bölümdeki eğitim/test ayrımı (241 / 61)
"""
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

yol = sys.argv[1] if len(sys.argv) > 1 else "heart-disease.csv"
df = pd.read_csv(yol, encoding="utf-8-sig").drop_duplicates().reset_index(drop=True)
_, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["target"])
veri = df.drop(columns="target")
veri["hastalik"] = 1 - df["target"]
veri["bolme"] = ["Test" if i in test.index else "Egitim" for i in df.index]
veri.to_csv("veri.csv", index=False)
print(veri.groupby(["bolme", "hastalik"]).size())

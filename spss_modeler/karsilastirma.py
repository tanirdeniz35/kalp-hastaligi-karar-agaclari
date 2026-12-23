"""Bölüm 6.9: scikit-learn Gini ağacı ile IBM SPSS Modeler C&R Tree karşılaştırması.

Tablo 8'i, McNemar kesin testini, ROC-AUC farkının eşleştirilmiş bootstrap güven
aralığını ve kök düğüm safsızlık azalmalarını üretir.

Kullanım (önce veri_hazirla.py ile veri.csv üretilmelidir):
    python karsilastirma.py veri.csv

SPSS modeli Python'da yeniden eğitilmez: Kalp_Karar_Agaci.str akışındaki ağacın
kuralları (Şekil 11) spss_yapragi() işlevine aktarılmıştır.
"""
import sys
from math import comb

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.tree import DecisionTreeClassifier

SEED = 42
TEKRAR = 4000


def spss_yapragi(r):
    """Gözlemin C&R Tree modelinde düştüğü yaprak."""
    if r.thal in (0, 2):
        if r.cp == 0:
            if r.exang == 0:
                return "A1" if r.ca <= 0 else "A2"
            return "A3" if r.age <= 53 else "A4"
        if r.oldpeak > 3.55:
            return "B0"
        return "B1" if r.age <= 56.5 else "B2"
    if r.oldpeak <= 0.9:
        if r.chol <= 240.5:
            return "C1" if r.cp == 0 else "C2"
        return "C3" if r.chol <= 262 else "C4"
    if r.cp in (0, 1):
        return "D1" if r.trestbps <= 112 else "D2"
    return "D3" if r.thalach <= 142 else "D4"


def olcutler(y, tahmin, skor):
    return {
        "Doğruluk": accuracy_score(y, tahmin),
        "Dengeli doğruluk": balanced_accuracy_score(y, tahmin),
        "Kesinlik": precision_score(y, tahmin),
        "Duyarlılık": recall_score(y, tahmin),
        "Özgüllük": recall_score(y, tahmin, pos_label=0),
        "Macro F1": f1_score(y, tahmin, average="macro"),
        "ROC-AUC": roc_auc_score(y, skor),
    }


def mcnemar_kesin(dogru_a, dogru_b):
    b, c = int((dogru_a & ~dogru_b).sum()), int((~dogru_a & dogru_b).sum())
    n = b + c
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
    return b, c, p


def gini(y):
    return 1 - y.mean() ** 2 - (1 - y.mean()) ** 2


def azalma(y, sol):
    return gini(y) - sol.mean() * gini(y[sol]) - (~sol).mean() * gini(y[~sol])


def main(yol):
    df = pd.read_csv(yol)
    X = [s for s in df.columns if s not in ("hastalik", "bolme")]
    df["yaprak"] = df.apply(spss_yapragi, axis=1)
    egitim, test = df[df["bolme"] == "Egitim"], df[df["bolme"] == "Test"]
    y = test["hastalik"].to_numpy()  # 1 = hastalık var

    # C&R Tree: yaprağın eğitim kümesindeki hasta oranı
    oran = egitim.groupby("yaprak")["hastalik"].mean()
    s_spss = test["yaprak"].map(oran).to_numpy()
    t_spss = (s_spss > 0.5).astype(int)
    egitim_dogruluk = ((egitim["yaprak"].map(oran) > 0.5) == egitim["hastalik"]).mean()

    # Bölümdeki Gini ağacı, Kaggle kodlamasıyla (0 = hasta) eğitilir
    agac = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=SEED)
    agac.fit(egitim[X], 1 - egitim["hastalik"])
    s_sk, t_sk = agac.predict_proba(test[X])[:, 0], 1 - agac.predict(test[X])

    print("Tablo 8")
    print(pd.DataFrame({"Gini ağacı (scikit-learn)": olcutler(y, t_sk, s_sk),
                        "C&R Tree (SPSS Modeler)": olcutler(y, t_spss, s_spss)})
          .T.round(4).to_string())
    print(f"\nC&R Tree eğitim doğruluğu: {egitim_dogruluk:.4f}")

    b, c, p = mcnemar_kesin(t_sk == y, t_spss == y)
    print(f"McNemar kesin testi: yalnız scikit-learn doğru = {b}, "
          f"yalnız C&R Tree doğru = {c}, p = {p:.4f}")

    rng, farklar = np.random.default_rng(SEED), []
    while len(farklar) < TEKRAR:
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y):
            farklar.append(roc_auc_score(y[i], s_spss[i]) - roc_auc_score(y[i], s_sk[i]))
    alt, ust = np.percentile(farklar, [2.5, 97.5])
    fark = roc_auc_score(y, s_spss) - roc_auc_score(y, s_sk)
    print(f"ROC-AUC farkı (C&R Tree − scikit-learn): {fark:+.4f}, "
          f"%95 GA [{alt:.4f}, {ust:.4f}] ({TEKRAR} tekrar)")

    hasta = egitim["hastalik"]
    print(f"Kök düğümde Gini azalması: thal {{0, 2}} = {azalma(hasta, egitim['thal'].isin([0, 2])):.4f}, "
          f"cp <= 0,5 = {azalma(hasta, egitim['cp'] <= 0.5):.4f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "veri.csv")

"""Karar ağaçları ve topluluk öğrenmesi ile kalp hastalığı sınıflandırması.

Kitap bölümündeki Tablo 5-7, özellik önemi sonuçları ve Şekil 1, 5, 6, 7'yi üretir.
Kullanım: python kalp_hastaligi_deneyleri.py heart-disease.csv

ÖNEMLİ: Kaggle dosyasında target kodu özgün UCI verisine göre terstir:
target = 0 -> kalp hastalığı VAR, target = 1 -> kalp hastalığı YOK.
Kesinlik ve duyarlılık hastalık sınıfı (0) pozitif alınarak hesaplanır.
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.tree import DecisionTreeClassifier, plot_tree

SEED = 42
HASTA = 0  # hastalık sınıfının dosyadaki kodu
CIKTI = Path("ciktilar")


def modeller(derinlik=4):
    return {
        "Decision Tree–Gini": DecisionTreeClassifier(
            criterion="gini", max_depth=derinlik, random_state=SEED),
        "Decision Tree–Entropi": DecisionTreeClassifier(
            criterion="entropy", max_depth=derinlik, random_state=SEED),
        "Bagging": BaggingClassifier(
            estimator=DecisionTreeClassifier(max_depth=derinlik),
            n_estimators=100, random_state=SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=derinlik, max_features="sqrt",
            random_state=SEED, oob_score=True),
    }


def hasta_olasiligi(model, X):
    return model.predict_proba(X)[:, list(model.classes_).index(HASTA)]


def olcutler(y, tahmin, skor):
    return {
        "Doğruluk": accuracy_score(y, tahmin),
        "Dengeli doğruluk": balanced_accuracy_score(y, tahmin),
        "Kesinlik": precision_score(y, tahmin, pos_label=HASTA, zero_division=0),
        "Duyarlılık": recall_score(y, tahmin, pos_label=HASTA),
        "Özgüllük": recall_score(y, tahmin, pos_label=1 - HASTA),
        "Macro F1": f1_score(y, tahmin, average="macro", zero_division=0),
        "ROC-AUC": roc_auc_score(y == HASTA, skor),
    }


def virgul(x, basamak):
    return f"{x:.{basamak}f}".replace(".", ",")


def sekil_1(y, ytr, yte):
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.8))
    renk = ["#cf8a6e", "#3b6e8f"]
    ad = ["Hastalık var (0)", "Hastalık yok (1)"]
    say = [(y == 0).sum(), (y == 1).sum()]
    for i, b in enumerate(ax[0].bar(ad, say, color=renk, width=.5)):
        ax[0].text(b.get_x() + b.get_width() / 2, say[i] + 3,
                   f"{say[i]}\n(%{virgul(100 * say[i] / len(y), 2)})",
                   ha="center", fontweight="bold")
    ax[0].set_title(f"(a) Tüm veri seti (n = {len(y)})", fontweight="bold")
    kume = [ytr, yte]
    for s in (0, 1):
        for j, k in enumerate(kume):
            n = (k == s).sum()
            x = j + (s - .5) * .36
            ax[1].bar(x, n, .34, color=renk[s], label=ad[s] if j == 0 else None)
            ax[1].text(x, n + 3, f"{n}\n(%{virgul(100 * n / len(k), 2)})",
                       ha="center", fontweight="bold")
    ax[1].set_xticks([0, 1], [f"Eğitim (n = {len(ytr)})", f"Test (n = {len(yte)})"])
    ax[1].set_title("(b) Eğitim ve test kümeleri", fontweight="bold")
    ax[1].legend(frameon=False)
    for a in ax:
        a.set_ylim(0, 205)
        a.set_ylabel("Gözlem sayısı")
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(CIKTI / "sekil_1.png", dpi=200)
    plt.close(fig)


def sekil_agac(model, sutunlar, dosya):
    turkce = {"age": "Yaş", "sex": "Cinsiyet", "cp": "Göğüs Ağrısı",
              "trestbps": "İstirahat KB", "chol": "Kolesterol", "fbs": "Açlık Şekeri",
              "restecg": "EKG", "thalach": "Maks. Kalp Hızı", "exang": "Egz. Anjina",
              "oldpeak": "ST Depresyonu", "slope": "ST Eğimi", "ca": "Boyalı Damar",
              "thal": "Talyum Testi"}
    fig, ax = plt.subplots(figsize=(23, 13))
    notlar = plot_tree(model, feature_names=[turkce[s] for s in sutunlar],
                       class_names=["Var (0)", "Yok (1)"], filled=True, rounded=True,
                       fontsize=13, ax=ax)
    for n in notlar:  # ondalık virgül; "[a, b]" içindeki ayırıcı virgüle dokunmaz
        n.set_text("\n".join(
            re.sub(r"(\d)\.0\b", r"\1", s) if s.startswith("value")
            else re.sub(r"(\d)\.(\d)", r"\1,\2", s)
            for s in n.get_text().replace("<=", "≤").split("\n")))
    fig.tight_layout()
    fig.savefig(CIKTI / dosya, dpi=150)
    plt.close(fig)


def sekil_7(matrisler):
    fig, ax = plt.subplots(2, 4, figsize=(16, 7.2))
    et = ["Var (0)", "Yok (1)"]
    for j, (ad, m) in enumerate(matrisler.items()):
        for i, (v, alt) in enumerate(((m, "Mutlak sayı"),
                                      (m / m.sum(1, keepdims=True), "Satır bazında normalize"))):
            a = ax[i, j]
            a.imshow(v, cmap="Blues", vmin=0, vmax=33 if i == 0 else 1)
            for r in range(2):
                for c in range(2):
                    koyu = v[r, c] > (16 if i == 0 else .5)
                    a.text(c, r, str(v[r, c]) if i == 0 else virgul(v[r, c], 2),
                           ha="center", va="center", fontsize=14, fontweight="bold",
                           color="white" if koyu else "black")
            a.set_xticks([0, 1], et)
            a.set_yticks([0, 1], et)
            a.set_xlabel("Tahmin")
            a.set_ylabel("Gerçek")
            a.set_title(f"{ad}\n{alt}", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(CIKTI / "sekil_7.png", dpi=200)
    plt.close(fig)


def main(yol):
    CIKTI.mkdir(exist_ok=True)
    df = pd.read_csv(yol, encoding="utf-8-sig").drop_duplicates().reset_index(drop=True)
    X, y = df.drop(columns=["target"]), df["target"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    print(f"n = {len(df)}; eğitim = {len(Xtr)}; test = {len(Xte)}")
    sekil_1(y, ytr, yte)

    # Tablo 5: çoğunluk sınıfı referansı ve dört model (derinlik 4)
    satir = {"Çoğunluk sınıfı": olcutler(yte, np.ones(len(yte), int), np.zeros(len(yte)))}
    matris, skor, egitilmis = {}, {}, {}
    for ad, m in modeller(4).items():
        m.fit(Xtr, ytr)
        t = m.predict(Xte)
        skor[ad], matris[ad], egitilmis[ad] = hasta_olasiligi(m, Xte), confusion_matrix(yte, t), m
        satir[ad] = olcutler(yte, t, skor[ad])
    tablo5 = pd.DataFrame(satir).T.round(4)
    tablo5.to_csv(CIKTI / "tablo_5.csv", encoding="utf-8-sig")
    print("\nTablo 5\n", tablo5.to_string())
    for ad, k in matris.items():  # satır/sütun sırası: 0 (hasta), 1 (sağlıklı)
        print(f"{ad}: TP={k[0, 0]} FN={k[0, 1]} FP={k[1, 0]} TN={k[1, 1]}")
    print("OOB (derinlik 4):", round(egitilmis["Random Forest"].oob_score_, 4))
    sekil_agac(egitilmis["Decision Tree–Gini"], X.columns, "sekil_5.png")
    sekil_agac(egitilmis["Decision Tree–Entropi"], X.columns, "sekil_6.png")
    sekil_7(matris)
    kok = np.mean([X.columns[t.tree_.feature[0]] == "cp"
                   for t in egitilmis["Bagging"].estimators_])
    print("Bagging ağaçlarında kökte cp seçilme oranı:", kok)

    # Özellik önemi
    rf = egitilmis["Random Forest"]
    perm = permutation_importance(rf, Xte, yte, n_repeats=30, random_state=SEED,
                                  scoring="accuracy")
    onem = pd.DataFrame({"MDI": rf.feature_importances_,
                         "Permütasyon (test)": perm.importances_mean}, index=X.columns)
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.25, random_state=SEED, stratify=ytr)
    rf_ic = modeller(4)["Random Forest"].fit(Xa, ya)
    onem["Permütasyon (doğrulama)"] = permutation_importance(
        rf_ic, Xv, yv, n_repeats=30, random_state=SEED, scoring="accuracy").importances_mean
    onem = onem.round(4).sort_values("MDI", ascending=False)
    onem.to_csv(CIKTI / "ozellik_onemi.csv", encoding="utf-8-sig")
    print(f"\nÖzellik önemi (doğrulama n = {len(Xv)})\n", onem.to_string())

    # Tablo 6: derinlik kısıtının etkisi
    satir = {}
    for d in (4, None):
        for ad, m in modeller(d).items():
            m.fit(Xtr, ytr)
            satir[(str(d), ad)] = {"Eğitim": m.score(Xtr, ytr), "Test": m.score(Xte, yte),
                                   "ROC-AUC": roc_auc_score(yte == HASTA, hasta_olasiligi(m, Xte)),
                                   "OOB": getattr(m, "oob_score_", np.nan)}
    tablo6 = pd.DataFrame(satir).T.round(4)
    tablo6.to_csv(CIKTI / "tablo_6.csv", encoding="utf-8-sig")
    print("\nTablo 6\n", tablo6.to_string())

    # Tablo 7: 5 kat x 10 tekrar
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    olc = ["accuracy", "balanced_accuracy", "f1_macro", "roc_auc"]
    satir = {}
    for ad, m in modeller(4).items():
        s = cross_validate(m, X, y, cv=cv, scoring=olc, n_jobs=4)
        satir[ad] = {o: f"{s['test_' + o].mean():.4f} ± {s['test_' + o].std():.4f}" for o in olc}
    tablo7 = pd.DataFrame(satir).T
    tablo7.to_csv(CIKTI / "tablo_7.csv", encoding="utf-8-sig")
    print("\nTablo 7\n", tablo7.to_string())

    # ROC-AUC ve AUC farkları için bootstrap %95 güven aralıkları.
    # Modeller aynı test gözlemlerinde değerlendirildiği için her tekrarda bütün
    # modellere aynı örneklem uygulanır (eşleştirilmiş bootstrap).
    rng, hasta = np.random.default_rng(SEED), (yte == HASTA).to_numpy()
    dagilim = {ad: [] for ad in skor}
    while len(dagilim["Bagging"]) < 2000:
        i = rng.integers(0, len(hasta), len(hasta))
        if hasta[i].all() or not hasta[i].any():
            continue
        for ad, p in skor.items():
            dagilim[ad].append(roc_auc_score(hasta[i], p[i]))
    d = {ad: np.array(v) for ad, v in dagilim.items()}
    d["Entropi − Gini"] = d["Decision Tree–Entropi"] - d["Decision Tree–Gini"]
    d["RF − Gini"] = d["Random Forest"] - d["Decision Tree–Gini"]
    print("\nBootstrap %95 GA")
    for ad, v in d.items():
        print(f"{ad}: [{np.percentile(v, 2.5):.4f}, {np.percentile(v, 97.5):.4f}]")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "heart-disease.csv")

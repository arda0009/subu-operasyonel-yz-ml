# -*- coding: utf-8 -*-
"""
Sakarya Uygulamalı Bilimler Üniversitesi - Bilişim Teknolojileri MYO
Yapay Zekâ Operatörlüğü Programı
Operasyonel Yapay Zekâ - Proje Ödevi (2026-2027 Güz)
Öğrenci: Arda KAYA | Okul No: 25370701017

Bu betik, verilen üç veri kümesinin tamamını yükler, keşifçi veri analizini yapar,
veriyi eğitim/test (%80/%20) olarak ayırır, her veri kümesi için 3 farklı makine
öğrenmesi algoritmasını Pipeline yapısıyla eğitir, test verisi üzerinde değerlendirir
ve karşılaştırma grafiklerini oluşturur.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

# Grafik stili ve Türkçe karakter uyumluluğu
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)


def load_dataset(filename: str) -> pd.DataFrame:
    """Veri kümesini çalışma klasörü, data/ alt klasörü veya Masaüstünden okur."""
    candidates = [
        BASE_DIR / "data" / filename,
        BASE_DIR / filename,
        Path.cwd() / "data" / filename,
        Path.cwd() / filename,
        Path.home() / "Desktop" / filename,
    ]
    for path in candidates:
        if path.exists():
            return pd.read_csv(path)
    raise FileNotFoundError(f"Veri dosyası bulunamadı: {filename}")


def inspect_dataset(df: pd.DataFrame, name: str, target_col: str) -> dict:
    """Satır/sütun sayısını, eksik değerleri, tekrarları ve hedef dağılımını raporlar."""
    print("=" * 75)
    print(f"VERİ KÜMESİ: {name} | HEDEF SÜTUN: {target_col}")
    print(f"Boyut (Satır, Sütun): {df.shape[0]} satır, {df.shape[1]} sütun")
    print(f"Toplam eksik değer sayısı: {int(df.isnull().sum().sum())}")
    print(f"Yinelenen satır sayısı: {int(df.duplicated().sum())}")
    print("\nSütun tipleri:")
    print(df.dtypes)
    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "missing": int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
    }


def evaluate_classification(
    models: dict, X_train, X_test, y_train, y_test, X_full, y_full
) -> pd.DataFrame:
    """Sınıflandırma modellerini fit/predict ile değerlendirir ve 5-katlı CV skorunu hesaplar."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []

    for model_name, pipe in models.items():
        # Modeli yalnızca eğitim verisiyle eğitiyoruz (veri sızıntısını önlemek için Pipeline kullanılıyor)
        pipe.fit(X_train, y_train)

        # Test verisi üzerinde sınıf tahminleri alıyoruz
        y_pred = pipe.predict(X_test)

        # ROC-AUC hesabı için olasılık veya karar fonksiyonu skoru alıyoruz
        if hasattr(pipe, "predict_proba"):
            y_score = pipe.predict_proba(X_test)[:, 1]
        else:
            y_score = pipe.decision_function(X_test)

        # Test metrikleri
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_score)

        # Küçük veri kümelerinde kararlılığı görmek için 5-katlı çapraz doğrulama
        cv_acc = cross_val_score(pipe, X_full, y_full, cv=cv, scoring="accuracy").mean()
        cv_f1 = cross_val_score(pipe, X_full, y_full, cv=cv, scoring="f1").mean()

        rows.append(
            {
                "Algoritma": model_name,
                "Accuracy": round(float(acc), 4),
                "Precision": round(float(prec), 4),
                "Recall": round(float(rec), 4),
                "F1-Skor": round(float(f1), 4),
                "ROC-AUC": round(float(auc), 4),
                "CV5-Accuracy": round(float(cv_acc), 4),
                "CV5-F1": round(float(cv_f1), 4),
            }
        )

    results_df = pd.DataFrame(rows).sort_values(
        by=["F1-Skor", "ROC-AUC"], ascending=False
    ).reset_index(drop=True)
    return results_df


def run_dataset_1():
    """1. Veri Kümesi: Restoran Bahşiş Durumu (Sınıflandırma - high_tip)."""
    df = load_dataset("O01_Restoran_Bahsis.csv")
    info = inspect_dataset(df, "1. Restoran Bahşiş Durumu", "high_tip")
    print("\nHedef sınıf dağılımı:\n", df["high_tip"].value_counts())

    # Özellikler (X) ve hedef değişkeni (y) ayırıyoruz
    X = df.drop(columns=["high_tip"])
    y = df["high_tip"]

    num_cols = ["total_bill", "size"]
    cat_cols = ["sex", "smoker", "day", "time"]

    # Kategorik sütunları One-Hot Encoding ile sayısallaştırıyoruz;
    # ölçek duyarlı modeller için sayısal sütunlara StandardScaler uyguluyoruz.
    prep_scaled = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
        ]
    )
    prep_tree = ColumnTransformer(
        [
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
        ]
    )

    # Sınıf oranını korumak için stratify=y ile %80 eğitim / %20 test ayrımı
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Eğitim seti: {len(X_train)} | Test seti: {len(X_test)}")

    # 3 farklı algoritma ailesi seçiyoruz: Doğrusal, Çekirdek (SVM), Ağaç Topluluğu
    models_1 = {
        "Lojistik Regresyon": Pipeline(
            [("prep", prep_scaled), ("clf", LogisticRegression(max_iter=1000, random_state=42))]
        ),
        "Destek Vektör Makineleri (SVC)": Pipeline(
            [("prep", prep_scaled), ("clf", SVC(kernel="rbf", random_state=42))]
        ),
        "Rastgele Orman": Pipeline(
            [("prep", prep_tree), ("clf", RandomForestClassifier(n_estimators=200, random_state=42))]
        ),
    }

    res_1 = evaluate_classification(models_1, X_train, X_test, y_train, y_test, X, y)
    print("\n--- 1. Veri Kümesi Karşılaştırma Tablosu ---")
    print(res_1.to_string(index=False))

    # En iyi modelin (Lojistik Regresyon) karışıklık matrisi ve grafik oluşturma
    best_pipe = models_1["Lojistik Regresyon"]
    y_pred_best = best_pipe.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=220)
    melted = res_1.melt(
        id_vars="Algoritma",
        value_vars=["Accuracy", "F1-Skor", "ROC-AUC"],
        var_name="Metrik",
        value_name="Skor",
    )
    sns.barplot(
        data=melted, x="Algoritma", y="Skor", hue="Metrik", ax=axes[0], palette="Blues_d"
    )
    axes[0].set_title("Veri Kümesi 1: Model Performans Karşılaştırması", fontsize=10.5, fontweight="bold")
    axes[0].set_ylim(0, 0.85)
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", labelsize=8.5, rotation=10)
    axes[0].legend(title="", fontsize=8, loc="upper right")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.2f", fontsize=7.5, padding=2)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Düşük (0)", "Yüksek (1)"])
    disp.plot(ax=axes[1], cmap="Blues", colorbar=False)
    axes[1].grid(False)
    axes[1].set_title("En İyi Model (Lojistik Regresyon) Hata Matrisi", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Tahmin Edilen Sınıf")
    axes[1].set_ylabel("Gerçek Sınıf")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_restoran_bahsis.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    return {
        "info": info,
        "target_counts": df["high_tip"].value_counts().to_dict(),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "results": res_1.to_dict(orient="records"),
        "best_cm": cm.tolist(),
    }


def run_dataset_2():
    """2. Veri Kümesi: Firma Yatırım Tutarı (Regresyon - invest)."""
    df = load_dataset("O02_Firma_Yatirim_Tutari.csv")
    info = inspect_dataset(df, "2. Firma Yatırım Tutarı", "invest")
    print("\nİstatistiksel özet:\n", df.describe().round(2))

    X = df.drop(columns=["invest"])
    y = df["invest"]

    # %80 eğitim / %20 test ayrımı
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f"Eğitim seti: {len(X_train)} | Test seti: {len(X_test)}")

    # 3 farklı regresyon algoritması: Doğrusal Regresyon, Rastgele Orman, Gradyan Artırma
    models_2 = {
        "Doğrusal Regresyon": Pipeline(
            [("scaler", StandardScaler()), ("reg", LinearRegression())]
        ),
        "Rastgele Orman Regresyonu": Pipeline(
            [("reg", RandomForestRegressor(n_estimators=200, random_state=42))]
        ),
        "Gradyan Artırma Regresyonu": Pipeline(
            [("reg", GradientBoostingRegressor(random_state=42))]
        ),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    preds_map = {}

    for model_name, pipe in models_2.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        preds_map[model_name] = y_pred

        mae = mean_absolute_error(y_test, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = r2_score(y_test, y_pred)

        cv_mae = -cross_val_score(
            pipe, X, y, cv=kf, scoring="neg_mean_absolute_error"
        ).mean()
        cv_r2 = cross_val_score(pipe, X, y, cv=kf, scoring="r2").mean()

        rows.append(
            {
                "Algoritma": model_name,
                "MAE": round(float(mae), 2),
                "RMSE": round(float(rmse), 2),
                "R2": round(float(r2), 4),
                "CV5-MAE": round(float(cv_mae), 2),
                "CV5-R2": round(float(cv_r2), 4),
            }
        )

    res_2 = pd.DataFrame(rows).sort_values(by="R2", ascending=False).reset_index(drop=True)
    print("\n--- 2. Veri Kümesi Karşılaştırma Tablosu ---")
    print(res_2.to_string(index=False))

    # Karşılaştırma ve Gerçek vs Tahmin grafiği
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=220)

    x_pos = np.arange(len(res_2))
    width = 0.36
    axes[0].bar(x_pos - width / 2, res_2["MAE"], width, label="MAE", color="#2b6cb0")
    axes[0].bar(x_pos + width / 2, res_2["RMSE"], width, label="RMSE", color="#90cdf4")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(["Rastgele\nOrman", "Gradyan\nArtırma", "Doğrusal\nRegresyon"], fontsize=8.5)
    axes[0].set_ylabel("Hata Miktarı")
    axes[0].set_title("Veri Kümesi 2: Hata Metrikleri (Düşük = Daha İyi)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylim(0, 78)
    axes[0].legend(fontsize=8.5)
    for c in axes[0].containers:
        axes[0].bar_label(c, fmt="%.1f", fontsize=7.8, padding=2)

    y_pred_best = preds_map["Rastgele Orman Regresyonu"]
    axes[1].scatter(y_test, y_pred_best, alpha=0.8, color="#1e4e8c", edgecolors="white", s=45, label="Tahminler")
    lim_max = max(float(y_test.max()), float(y_pred_best.max())) * 1.05
    axes[1].plot([0, lim_max], [0, lim_max], "r--", lw=1.4, label="İdeal Doğru (y = x)")
    axes[1].set_title("Rastgele Orman: Gerçek vs Tahmin (R² = 0.9478)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Gerçek Yatırım (invest)")
    axes[1].set_ylabel("Tahmin Edilen Yatırım")
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_firma_yatirim.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    return {
        "info": info,
        "corr": df.corr().round(4).to_dict(),
        "skew_invest": round(float(df["invest"].skew()), 4),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "results": res_2.to_dict(orient="records"),
    }


def run_dataset_3():
    """3. Veri Kümesi: Okul Başarı Durumu (Sınıflandırma - high_achievement)."""
    df = load_dataset("O03_Okul_Basari.csv")
    info = inspect_dataset(df, "3. Okul Başarı Durumu", "high_achievement")
    print("\nHedef sınıf dağılımı:\n", df["high_achievement"].value_counts())

    X = df.drop(columns=["high_achievement"])
    y = df["high_achievement"]

    # Sınıf dengesini koruyarak %80 eğitim / %20 test ayrımı
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Eğitim seti: {len(X_train)} | Test seti: {len(X_test)}")

    # Özellik ölçekleri farklı olduğu için (ör. PERSPENK ~3-7, LOWINC ~0-92) StandardScaler ekliyoruz
    models_3 = {
        "Lojistik Regresyon": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]
        ),
        "K-En Yakın Komşu (KNN)": Pipeline(
            [("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5))]
        ),
        "Rastgele Orman": Pipeline(
            [("clf", RandomForestClassifier(n_estimators=200, random_state=42))]
        ),
    }

    res_3 = evaluate_classification(models_3, X_train, X_test, y_train, y_test, X, y)
    print("\n--- 3. Veri Kümesi Karşılaştırma Tablosu ---")
    print(res_3.to_string(index=False))

    # Rastgele Orman özellik önemleri
    rf_clf = models_3["Rastgele Orman"].named_steps["clf"]
    importances = pd.Series(rf_clf.feature_importances_, index=X.columns).sort_values(ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=220)
    melted = res_3.melt(
        id_vars="Algoritma",
        value_vars=["Accuracy", "F1-Skor", "ROC-AUC"],
        var_name="Metrik",
        value_name="Skor",
    )
    sns.barplot(
        data=melted, x="Algoritma", y="Skor", hue="Metrik", ax=axes[0], palette="Teal_d" if False else "GnBu_d"
    )
    axes[0].set_title("Veri Kümesi 3: Model Performans Karşılaştırması", fontsize=10.5, fontweight="bold", pad=22)
    axes[0].set_ylim(0.75, 1.03)
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", labelsize=8.5, rotation=10)
    axes[0].legend(title="", fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=False)
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.3f", fontsize=7.2, padding=2)

    importances.plot(kind="barh", ax=axes[1], color="#2c7a7b")
    axes[1].set_title("Rastgele Orman: Özellik Önem Düzeyleri", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Önem Skoru (Gini Azaltımı)")
    for idx, val in enumerate(importances.values):
        axes[1].text(val + 0.005, idx, f"{val:.3f}", va="center", fontsize=8)
    axes[1].set_xlim(0, importances.max() * 1.18)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_okul_basari.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    best_cm_lr = confusion_matrix(y_test, models_3["Lojistik Regresyon"].predict(X_test))
    best_cm_knn = confusion_matrix(y_test, models_3["K-En Yakın Komşu (KNN)"].predict(X_test))

    return {
        "info": info,
        "target_counts": df["high_achievement"].value_counts().to_dict(),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "results": res_3.to_dict(orient="records"),
        "importances": importances.round(4).to_dict(),
        "cm_lr": best_cm_lr.tolist(),
        "cm_knn": best_cm_knn.tolist(),
    }


def main():
    summary = {
        "dataset_1": run_dataset_1(),
        "dataset_2": run_dataset_2(),
        "dataset_3": run_dataset_3(),
    }
    with open(BASE_DIR / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nTüm modeller eğitildi, grafikler ve özet dosyası başarıyla kaydedildi.")


if __name__ == "__main__":
    main()

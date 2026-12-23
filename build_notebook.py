# -*- coding: utf-8 -*-
"""
Google Colab ve Jupyter Notebook uyumlu Operasyonel_YZ_Odev.ipynb dosyasını oluşturur.
"""

from pathlib import Path
import nbformat as nbf

BASE_DIR = Path(__file__).resolve().parent

nb = nbf.v4.new_notebook()
cells = []

# Başlık ve Amaç
cells.append(nbf.v4.new_markdown_cell("""# Operasyonel Yapay Zekâ – Proje Ödevi
**Sakarya Uygulamalı Bilimler Üniversitesi | Bilişim Teknolojileri MYO | Yapay Zekâ Operatörlüğü Programı**  
**Dönem:** 2026–2027 Güz &nbsp;|&nbsp; **Öğrenci:** Arda KAYA &nbsp;|&nbsp; **Okul No:** 25370701017

Bu defterde verilen üç veri kümesinin tamamı (`O01_Restoran_Bahsis.csv`, `O02_Firma_Yatirim_Tutari.csv`, `O03_Okul_Basari.csv`) incelenmiş, gerekli ön işleme adımları uygulanmış, her veri kümesi **%80 eğitim / %20 test** olarak bölünmüş ve her problem için **3 farklı makine öğrenmesi algoritması** eğitilerek karşılaştırılmıştır.
"""))

# Kütüphane yükleme ve yardımcı fonksiyonlar
cells.append(nbf.v4.new_code_cell("""# Gerekli temel ve makine öğrenmesi kütüphanelerini içe aktarıyoruz
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay,
    mean_absolute_error, mean_squared_error, r2_score
)

# Görselleştirme ayarları
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["axes.unicode_minus"] = False

def veri_yukle(dosya_adi: str) -> pd.DataFrame:
    \"\"\"CSV dosyasını yerel klasör, data/ alt klasörü veya Colab /content/ yolundan okur.\"\"\"
    adaylar = [
        Path("data") / dosya_adi,
        Path(dosya_adi),
        Path("/content/data") / dosya_adi,
        Path("/content") / dosya_adi,
    ]
    for yol in adaylar:
        if yol.exists():
            return pd.read_csv(yol)
    raise FileNotFoundError(f"{dosya_adi} bulunamadı. Dosyayı çalışma dizinine yükleyiniz.")
"""))

# --- VERİ KÜMESİ 1 ---
cells.append(nbf.v4.new_markdown_cell("""---
## 1. Veri Kümesi: Restoran Bahşiş Durumu (`O01_Restoran_Bahsis.csv`)
- **Problem Türü:** İkili Sınıflandırma (`high_tip`: 0 = Düşük/Normal Bahşiş, 1 = Yüksek Bahşiş)
- **Hedef Sütun:** `high_tip`
- **Kullanılan 3 Algoritma:** Lojistik Regresyon, Destek Vektör Makineleri (SVC - RBF), Rastgele Orman (Random Forest)
"""))

cells.append(nbf.v4.new_code_cell("""# 1.1 Veriyi yükleme ve yapısal inceleme
df1 = veri_yukle("O01_Restoran_Bahsis.csv")
print(f"Satır sayısı: {df1.shape[0]} | Sütun sayısı: {df1.shape[1]}")
print("Eksik değerler:\\n", df1.isnull().sum())
print("Yinelenen satır sayısı:", df1.duplicated().sum())
print("\\nHedef sınıf dağılımı (high_tip):")
print(df1["high_tip"].value_counts())
df1.head()
"""))

cells.append(nbf.v4.new_code_cell("""# 1.2 Özellik/Hedef ayrımı, ön işleme ve %80 / %20 Eğitim-Test bölünmesi
X1 = df1.drop(columns=["high_tip"])
y1 = df1["high_tip"]

# Sayısal ve kategorik sütunları ayırıyoruz
num_cols_1 = ["total_bill", "size"]
cat_cols_1 = ["sex", "smoker", "day", "time"]

# Kategorik değişkenlere One-Hot Encoding uyguluyoruz (ilk kategoriyi düşerek çoklu doğrusallığı önlüyoruz).
# Ölçek duyarlı algoritmalar (LR, SVC) için StandardScaler kullanıyoruz; Pipeline veri sızıntısını engeller.
prep1_scaled = ColumnTransformer([
    ("num", StandardScaler(), num_cols_1),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols_1),
])
prep1_tree = ColumnTransformer([
    ("num", "passthrough", num_cols_1),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols_1),
])

# Sınıf dengesini eğitim ve testte aynı tutmak için stratify=y1 kullanıyoruz
X1_train, X1_test, y1_train, y1_test = train_test_split(
    X1, y1, test_size=0.20, random_state=42, stratify=y1
)
print(f"Eğitim seti: {X1_train.shape[0]} satır | Test seti: {X1_test.shape[0]} satır")

# 3 farklı algoritma ailesi tanımlama
modeller_1 = {
    "Lojistik Regresyon": Pipeline([("prep", prep1_scaled), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
    "Destek Vektör Makineleri (SVC)": Pipeline([("prep", prep1_scaled), ("clf", SVC(kernel="rbf", random_state=42))]),
    "Rastgele Orman": Pipeline([("prep", prep1_tree), ("clf", RandomForestClassifier(n_estimators=200, random_state=42))]),
}

cv5_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
sonuclar_1 = []

for ad, pipe in modeller_1.items():
    pipe.fit(X1_train, y1_train)             # Modeli eğitim verisiyle eğit
    tahmin = pipe.predict(X1_test)           # Test verisi üzerinde tahmin üret
    skor = pipe.predict_proba(X1_test)[:, 1] if hasattr(pipe, "predict_proba") else pipe.decision_function(X1_test)
    sonuclar_1.append({
        "Algoritma": ad,
        "Accuracy": round(accuracy_score(y1_test, tahmin), 4),
        "Precision": round(precision_score(y1_test, tahmin, zero_division=0), 4),
        "Recall": round(recall_score(y1_test, tahmin, zero_division=0), 4),
        "F1-Skor": round(f1_score(y1_test, tahmin, zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y1_test, skor), 4),
        "CV5-Accuracy": round(cross_val_score(pipe, X1, y1, cv=cv5_strat, scoring="accuracy").mean(), 4),
    })

tablo_1 = pd.DataFrame(sonuclar_1).sort_values(by=["F1-Skor", "ROC-AUC"], ascending=False).reset_index(drop=True)
tablo_1
"""))

cells.append(nbf.v4.new_code_cell("""# 1.3 Performans grafiği ve en iyi modelin hata (karışıklık) matrisi
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
melted1 = tablo_1.melt(id_vars="Algoritma", value_vars=["Accuracy", "F1-Skor", "ROC-AUC"], var_name="Metrik", value_name="Skor")
sns.barplot(data=melted1, x="Algoritma", y="Skor", hue="Metrik", ax=axes[0], palette="Blues_d")
axes[0].set_title("Veri Kümesi 1: Model Performans Karşılaştırması", fontweight="bold")
axes[0].set_ylim(0, 0.85)
axes[0].set_xlabel("")
axes[0].tick_params(axis="x", rotation=10)
for c in axes[0].containers:
    axes[0].bar_label(c, fmt="%.2f", fontsize=8, padding=2)

cm1 = confusion_matrix(y1_test, modeller_1["Lojistik Regresyon"].predict(X1_test))
ConfusionMatrixDisplay(cm1, display_labels=["Düşük (0)", "Yüksek (1)"]).plot(ax=axes[1], cmap="Blues", colorbar=False)
axes[1].grid(False)
axes[1].set_title("En İyi Model (Lojistik Regresyon) Hata Matrisi", fontweight="bold")
axes[1].set_xlabel("Tahmin Edilen")
axes[1].set_ylabel("Gerçek")
plt.tight_layout()
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""**1. Veri Kümesi Yorumu:**  
Test kümesinde **Lojistik Regresyon** (Accuracy: **0.6735**, F1-Skor: **0.6364**, ROC-AUC: **0.7239**) hem Rastgele Orman'dan (F1: 0.5238) hem de SVC'den (F1: 0.4762) belirgin şekilde daha iyi performans göstermiştir. Bunun temel nedeni veri kümesinin küçük olması (244 gözlem) ve bahşiş oranı üzerinde insan davranışından kaynaklanan gürültünün yüksek olmasıdır; ayrıca `total_bill` ile `high_tip` arasında doğrusal sayılabilecek negatif bir ilişki ($r = -0.236$) bulunmaktadır. Bu koşullarda karmaşık ağaç/çekirdek modelleri eğitim gürültüsünü ezberlemeye (overfitting) yatkınken, Lojistik Regresyon düşük varyanslı doğrusal sınırı sayesinde daha iyi genelleme yapmıştır.
"""))

# --- VERİ KÜMESİ 2 ---
cells.append(nbf.v4.new_markdown_cell("""---
## 2. Veri Kümesi: Firma Yatırım Tutarı (`O02_Firma_Yatirim_Tutari.csv`)
- **Problem Türü:** Regresyon (`invest`: Firmanın yatırım tutarı)
- **Hedef Sütun:** `invest`
- **Kullanılan 3 Algoritma:** Çoklu Doğrusal Regresyon, Rastgele Orman Regresyonu, Gradyan Artırma Regresyonu
"""))

cells.append(nbf.v4.new_code_cell("""# 2.1 Veriyi yükleme ve istatistiksel inceleme
df2 = veri_yukle("O02_Firma_Yatirim_Tutari.csv")
print(f"Satır sayısı: {df2.shape[0]} | Sütun sayısı: {df2.shape[1]}")
print("Eksik değerler:\\n", df2.isnull().sum())
print(f"Hedef (invest) çarpıklığı (skewness): {df2['invest'].skew():.2f}")
print("\\nKorelasyon Matrisi:")
print(df2.corr().round(4))
df2.describe().round(2)
"""))

cells.append(nbf.v4.new_code_cell("""# 2.2 Eğitim-Test ayrımı (%80 / %20) ve 3 Regresyon Modelinin Eğitimi
X2 = df2.drop(columns=["invest"])
y2 = df2["invest"]

X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y2, test_size=0.20, random_state=42
)
print(f"Eğitim seti: {X2_train.shape[0]} satır | Test seti: {X2_test.shape[0]} satır")

modeller_2 = {
    "Doğrusal Regresyon": Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]),
    "Rastgele Orman Regresyonu": Pipeline([("reg", RandomForestRegressor(n_estimators=200, random_state=42))]),
    "Gradyan Artırma Regresyonu": Pipeline([("reg", GradientBoostingRegressor(random_state=42))]),
}

kf5 = KFold(n_splits=5, shuffle=True, random_state=42)
sonuclar_2 = []

for ad, pipe in modeller_2.items():
    pipe.fit(X2_train, y2_train)       # Eğitim verisiyle fit()
    tahmin = pipe.predict(X2_test)     # Test verisiyle predict()
    sonuclar_2.append({
        "Algoritma": ad,
        "MAE": round(mean_absolute_error(y2_test, tahmin), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(y2_test, tahmin))), 2),
        "R2": round(r2_score(y2_test, tahmin), 4),
        "CV5-MAE": round(-cross_val_score(pipe, X2, y2, cv=kf5, scoring="neg_mean_absolute_error").mean(), 2),
        "CV5-R2": round(cross_val_score(pipe, X2, y2, cv=kf5, scoring="r2").mean(), 4),
    })

tablo_2 = pd.DataFrame(sonuclar_2).sort_values(by="R2", ascending=False).reset_index(drop=True)
tablo_2
"""))

cells.append(nbf.v4.new_code_cell("""# 2.3 Hata metrikleri ve Gerçek vs Tahmin saçılım grafiği
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
x_pos = np.arange(len(tablo_2))
w = 0.36
axes[0].bar(x_pos - w/2, tablo_2["MAE"], w, label="MAE", color="#2b6cb0")
axes[0].bar(x_pos + w/2, tablo_2["RMSE"], w, label="RMSE", color="#90cdf4")
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(["Rastgele Orman", "Gradyan Artırma", "Doğrusal Regresyon"], fontsize=8.5)
axes[0].set_ylabel("Hata Miktarı")
axes[0].set_ylim(0, 78)
axes[0].set_title("Veri Kümesi 2: MAE ve RMSE Karşılaştırması", fontweight="bold")
axes[0].legend()
for c in axes[0].containers:
    axes[0].bar_label(c, fmt="%.1f", fontsize=8, padding=2)

y2_pred_best = modeller_2["Rastgele Orman Regresyonu"].predict(X2_test)
axes[1].scatter(y2_test, y2_pred_best, alpha=0.8, color="#1e4e8c", edgecolors="white", s=45, label="Tahminler")
lim = max(y2_test.max(), y2_pred_best.max()) * 1.05
axes[1].plot([0, lim], [0, lim], "r--", lw=1.4, label="İdeal Doğru (y = x)")
axes[1].set_title("Rastgele Orman: Gerçek vs Tahmin (R² = 0.9478)", fontweight="bold")
axes[1].set_xlabel("Gerçek Yatırım (invest)")
axes[1].set_ylabel("Tahmin Edilen Yatırım")
axes[1].legend()
plt.tight_layout()
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""**2. Veri Kümesi Yorumu:**  
Tüm modeller $R^2 > 0.93$ ile yüksek açıklayıcılık sunsa da **Rastgele Orman Regresyonu** en düşük hataları (**MAE = 29.77**, **RMSE = 55.60**) ve en yüksek açıklayıcılığı (**R² = 0.9478**) elde etmiştir. Yatırım tutarı (`invest`) sağa çarpık bir dağılıma sahiptir (medyan 52.36 iken maksimum 1486.70'e ulaşmaktadır). Doğrusal Regresyon tüm ölçeklerde tek bir sabit eğim kullandığı için küçük ve orta ölçekli firmalarda sistematik sapmalar (MAE = 41.89) üretirken; Rastgele Orman veriyi yerel ölçek bölgelerine bölerek hem küçük firmalarda düşük hata hem de yüksek yatırımlı büyük firmalarda daha isabetli tahmin sağlamıştır.
"""))

# --- VERİ KÜMESİ 3 ---
cells.append(nbf.v4.new_markdown_cell("""---
## 3. Veri Kümesi: Okul Başarı Durumu (`O03_Okul_Basari.csv`)
- **Problem Türü:** İkili Sınıflandırma (`high_achievement`: 0 = Düşük/Orta Başarı, 1 = Yüksek Başarı)
- **Hedef Sütun:** `high_achievement`
- **Kullanılan 3 Algoritma:** K-En Yakın Komşu (KNN), Lojistik Regresyon, Rastgele Orman
"""))

cells.append(nbf.v4.new_code_cell("""# 3.1 Veriyi yükleme ve özelliklerin hedefle ilişkisini inceleme
df3 = veri_yukle("O03_Okul_Basari.csv")
print(f"Satır sayısı: {df3.shape[0]} | Sütun sayısı: {df3.shape[1]}")
print("Eksik değerler:\\n", df3.isnull().sum())
print("\\nHedef sınıf dağılımı (high_achievement):")
print(df3["high_achievement"].value_counts())
print("\\nHedef ile Pearson Korelasyonları:")
print(df3.corr()["high_achievement"].sort_values().round(4))
"""))

cells.append(nbf.v4.new_code_cell("""# 3.2 Ölçeklendirme, %80 / %20 Eğitim-Test bölünmesi ve 3 Sınıflandırma Modeli
X3 = df3.drop(columns=["high_achievement"])
y3 = df3["high_achievement"]

X3_train, X3_test, y3_train, y3_test = train_test_split(
    X3, y3, test_size=0.20, random_state=42, stratify=y3
)
print(f"Eğitim seti: {X3_train.shape[0]} satır | Test seti: {X3_test.shape[0]} satır")

# Değişken ölçekleri çok farklı (ör. PERSPENK ~3-7, LOWINC 0-92) olduğu için KNN ve LR'de StandardScaler şarttır
modeller_3 = {
    "K-En Yakın Komşu (KNN)": Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5))]),
    "Lojistik Regresyon": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
    "Rastgele Orman": Pipeline([("clf", RandomForestClassifier(n_estimators=200, random_state=42))]),
}

sonuclar_3 = []
for ad, pipe in modeller_3.items():
    pipe.fit(X3_train, y3_train)
    tahmin = pipe.predict(X3_test)
    olasilik = pipe.predict_proba(X3_test)[:, 1]
    sonuclar_3.append({
        "Algoritma": ad,
        "Accuracy": round(accuracy_score(y3_test, tahmin), 4),
        "Precision": round(precision_score(y3_test, tahmin), 4),
        "Recall": round(recall_score(y3_test, tahmin), 4),
        "F1-Skor": round(f1_score(y3_test, tahmin), 4),
        "ROC-AUC": round(roc_auc_score(y3_test, olasilik), 4),
        "CV5-Accuracy": round(cross_val_score(pipe, X3, y3, cv=cv5_strat, scoring="accuracy").mean(), 4),
    })

tablo_3 = pd.DataFrame(sonuclar_3).sort_values(by=["F1-Skor", "ROC-AUC"], ascending=False).reset_index(drop=True)
tablo_3
"""))

cells.append(nbf.v4.new_code_cell("""# 3.3 Performans Karşılaştırması ve Özellik Önem Düzeyleri
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
melted3 = tablo_3.melt(id_vars="Algoritma", value_vars=["Accuracy", "F1-Skor", "ROC-AUC"], var_name="Metrik", value_name="Skor")
sns.barplot(data=melted3, x="Algoritma", y="Skor", hue="Metrik", ax=axes[0], palette="GnBu_d")
axes[0].set_title("Veri Kümesi 3: Model Performans Karşılaştırması", fontweight="bold", pad=22)
axes[0].set_ylim(0.75, 1.03)
axes[0].set_xlabel("")
axes[0].tick_params(axis="x", rotation=10)
axes[0].legend(title="", fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=False)
for c in axes[0].containers:
    axes[0].bar_label(c, fmt="%.3f", fontsize=7.5, padding=2)

rf3 = modeller_3["Rastgele Orman"].named_steps["clf"]
onemler = pd.Series(rf3.feature_importances_, index=X3.columns).sort_values(ascending=True)
onemler.plot(kind="barh", ax=axes[1], color="#2c7a7b")
axes[1].set_title("Rastgele Orman: Özellik Önem Düzeyleri", fontweight="bold")
axes[1].set_xlabel("Önem Skoru (Gini Azaltımı)")
for i, v in enumerate(onemler.values):
    axes[1].text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
axes[1].set_xlim(0, onemler.max() * 1.18)
plt.tight_layout()
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""**3. Veri Kümesi Yorumu:**  
Her üç algoritma da test setinde **%88.52 Accuracy** (61 test okulunun 54'ünde doğru tahmin) ile çok güçlü sonuç vermiştir. Metrik ayrıntılarına bakıldığında **K-En Yakın Komşu (KNN)** daha yüksek Recall (0.8571) sayesinde en yüksek **F1-Skorunu (0.8727)** elde ederken, **Lojistik Regresyon** ise en yüksek **ROC-AUC (0.9567)** ve **Precision (0.9200)** değerine ulaşmıştır. 5-katlı çapraz doğrulamada ise Rastgele Orman (%83.81) ve Lojistik Regresyon (%82.84) kararlılıkta öne çıkmıştır. Bunun nedeni `LOWINC` (düşük gelirli öğrenci oranı, $r = -0.685$, RF önem skoru %40.3) ve `PCTAF` ($r = +0.358$, önem skoru %15.2) değişkenlerinin sınıf ayrımını büyük ölçüde belirleyen güçlü ve düzgün bir sınır oluşturmasıdır.
"""))

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.12",
    },
}

out_path = BASE_DIR / "Operasyonel_YZ_Odev.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Notebook oluşturuldu: {out_path}")

# Operasyonel Yapay Zekâ — Sınıflandırma ve Regresyon Pipeline Sistemi

Sakarya Uygulamalı Bilimler Üniversitesi (SUBÜ) Yapay Zekâ Operatörlüğü programı kapsamında geliştirilen, kategorik ve sayısal özellikleri `ColumnTransformer` + `Pipeline` yapısıyla işleyen makine öğrenmesi projesidir.

## Kapsam ve Veri Kümeleri
1. **Restoran Bahşiş Durumu (`O01_Restoran_Bahsis.csv`):** 244 kayıt, ikili sınıflandırma (`OneHotEncoder` + `StandardScaler`) — Lojistik Regresyon (ROC-AUC: 0,7239), SVC, Rastgele Orman.
2. **Firma Yatırım Tutarı (`O02_Firma_Yatirim_Tutari.csv`):** 220 kayıt, regresyon — Rastgele Orman Regresyonu (R² = 0,9478), Gradyan Artırma Regresyonu, Doğrusal Regresyon.
3. **Okul Başarı Durumu (`O03_Okul_Basari.csv`):** 303 kayıt, ikili sınıflandırma — KNN, Lojistik Regresyon (%88,52 Accuracy, ROC-AUC: 0,9567), Rastgele Orman.

## Teknik Özellikler
- `ColumnTransformer` ile sayısal/kategorik sütun ayrımı ve `Pipeline` ile sızıntısız eğitim/test ayrımı
- 5-katlı çapraz doğrulama ve özellik önem sıralaması
- Otomatik görselleştirme ve özet JSON çıktısı (`results_summary.json`)

## Çalıştırma
```bash
pip install -r requirements.txt
python operasyonel_yz_odev.py
```

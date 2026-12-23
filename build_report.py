# -*- coding: utf-8 -*-
"""
results_summary.json ve figures/*.png dosyalarından 4 sayfalık HTML raporu üretir
ve Microsoft Edge headless (--print-to-pdf) ile PDF'ye dönüştürür.
"""

import base64
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"

with open(BASE_DIR / "results_summary.json", "r", encoding="utf-8") as f:
    summary = json.load(f)


def img_to_b64(filename: str) -> str:
    data = (FIG_DIR / filename).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


fig1_b64 = img_to_b64("fig1_restoran_bahsis.png")
fig2_b64 = img_to_b64("fig2_firma_yatirim.png")
fig3_b64 = img_to_b64("fig3_okul_basari.png")
cover_b64 = "data:image/png;base64," + base64.b64encode((BASE_DIR / "cover_clean_bg.png").read_bytes()).decode("ascii")

d1 = summary["dataset_1"]
d2 = summary["dataset_2"]
d3 = summary["dataset_3"]


def fmt_rows_cls(rows, highlight_best=True):
    html_rows = []
    for idx, r in enumerate(rows):
        cls = ' class="best-row"' if (highlight_best and idx == 0) else ""
        html_rows.append(
            f"<tr{cls}>"
            f"<td>{r['Algoritma']}</td>"
            f"<td>{r['Accuracy']:.4f}</td>"
            f"<td>{r['Precision']:.4f}</td>"
            f"<td>{r['Recall']:.4f}</td>"
            f"<td>{r['F1-Skor']:.4f}</td>"
            f"<td>{r['ROC-AUC']:.4f}</td>"
            f"<td>{r['CV5-Accuracy']:.4f}</td>"
            f"</tr>"
        )
    return "\n".join(html_rows)


def fmt_rows_reg(rows):
    html_rows = []
    for idx, r in enumerate(rows):
        cls = ' class="best-row"' if idx == 0 else ""
        html_rows.append(
            f"<tr{cls}>"
            f"<td>{r['Algoritma']}</td>"
            f"<td>{r['MAE']:.2f}</td>"
            f"<td>{r['RMSE']:.2f}</td>"
            f"<td>{r['R2']:.4f}</td>"
            f"<td>{r['CV5-MAE']:.2f}</td>"
            f"<td>{r['CV5-R2']:.4f}</td>"
            f"</tr>"
        )
    return "\n".join(html_rows)


html_content = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>Operasyonel Yapay Zekâ - Proje Ödevi Raporu</title>
<style>
  @page {{
    size: A4;
    margin: 10.5mm 13mm 11mm 13mm;
  }}
  @page cover {{
    size: A4;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
  }}
  .cover-page {{
    page: cover;
    page-break-after: always;
    position: relative;
    width: 210mm;
    height: 297mm;
    overflow: hidden;
  }}
  .cover-bg {{
    width: 100%;
    height: 100%;
    object-fit: fill;
    display: block;
  }}
  .cover-term {{
    position: absolute;
    top: 41.8%;
    left: 0;
    right: 0;
    text-align: center;
    font-size: 11.5pt;
    font-weight: 700;
    color: #0b2e6b;
    letter-spacing: 0.6px;
  }}
  .cover-title-wrap {{
    position: absolute;
    top: 48.2%;
    left: 0;
    right: 0;
    text-align: center;
  }}
  .cover-course {{
    font-size: 16pt;
    font-weight: 700;
    color: #0b3b91;
    margin-bottom: 4px;
    letter-spacing: 0.3px;
  }}
  .cover-main {{
    font-size: 30pt;
    font-weight: 800;
    color: #0d47a1;
    letter-spacing: 1px;
    line-height: 1.05;
  }}
  .cover-bar {{
    width: 58px;
    height: 5px;
    background: #0d47a1;
    margin: 8px auto 0 auto;
    border-radius: 2px;
  }}
  .cover-student {{
    position: absolute;
    top: 61.8%;
    left: 11.8%;
    width: 76%;
    color: #0b2e6b;
  }}
  .cover-student-hd {{
    font-size: 11.5pt;
    font-weight: 700;
    margin-bottom: 8px;
  }}
  .cover-info-table {{
    border-collapse: collapse;
    width: auto;
    margin: 0;
    font-size: 11pt;
  }}
  .cover-info-table td {{
    border: none !important;
    background: transparent !important;
    padding: 3px 8px 3px 0;
    color: #0b2e6b;
    font-weight: 500;
  }}
  .cover-info-table td.lbl {{
    width: 115px;
    font-weight: 600;
  }}
  body {{
    font-family: "Segoe UI", "Calibri", Arial, sans-serif;
    font-size: 9.0pt;
    line-height: 1.38;
    color: #1e293b;
    margin: 0;
    padding: 0;
  }}
  .page {{
    page-break-after: always;
  }}
  .page:last-child {{
    page-break-after: auto;
  }}
  .header-banner {{
    background: linear-gradient(135deg, #0f2942 0%, #1d4ed8 100%);
    color: #ffffff;
    padding: 10px 16px;
    border-radius: 7px;
    margin-bottom: 8px;
  }}
  .header-uni {{
    font-size: 8.2pt;
    letter-spacing: 0.4px;
    opacity: 0.92;
    font-weight: 600;
    text-transform: uppercase;
  }}
  .header-title {{
    font-size: 13.8pt;
    font-weight: 700;
    margin: 2px 0 1px 0;
  }}
  .header-sub {{
    font-size: 8.4pt;
    opacity: 0.9;
  }}
  h2 {{
    font-size: 10.9pt;
    color: #0f2942;
    border-bottom: 2px solid #2563eb;
    padding-bottom: 2px;
    margin: 7px 0 5px 0;
  }}
  h3 {{
    font-size: 9.8pt;
    color: #1e3a8a;
    margin: 7px 0 3px 0;
  }}
  p {{
    margin: 0 0 5px 0;
    text-align: left;
  }}
  ul {{
    margin: 2px 0 6px 0;
    padding-left: 17px;
  }}
  li {{
    margin-bottom: 2px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 5px 0 6px 0;
    font-size: 8.3pt;
  }}
  th {{
    background-color: #1e3a8a;
    color: #ffffff;
    font-weight: 600;
    text-align: left;
    padding: 4.5px 6px;
    border: 1px solid #cbd5e1;
  }}
  td {{
    padding: 4px 6px;
    border: 1px solid #cbd5e1;
  }}
  tr:nth-child(even) td {{
    background-color: #f8fafc;
  }}
  tr.best-row td {{
    background-color: #eff6ff;
    font-weight: 600;
    color: #0f2942;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 7px;
    margin: 4px 0 6px 0;
  }}
  .kpi-card {{
    background: #f1f5f9;
    border-left: 3.5px solid #2563eb;
    padding: 4px 7px;
    border-radius: 4px;
  }}
  .kpi-label {{
    font-size: 7.5pt;
    color: #475569;
    text-transform: uppercase;
    font-weight: 600;
  }}
  .kpi-val {{
    font-size: 10.5pt;
    font-weight: 700;
    color: #0f172a;
    margin-top: 1px;
  }}
  .fig-box {{
    text-align: center;
    margin: 6px 0 7px 0;
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 5px;
    padding: 5px;
  }}
  .fig-box img {{
    max-width: 100%;
    max-height: 158px;
    height: auto;
  }}
  .fig-caption {{
    font-size: 7.8pt;
    color: #475569;
    margin-top: 2px;
  }}
  .comment-box {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 4px solid #0284c7;
    padding: 7px 10px;
    border-radius: 4px;
    margin-top: 5px;
  }}
  .comment-title {{
    font-weight: 700;
    color: #0369a1;
    font-size: 9.2pt;
    margin-bottom: 3px;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }}
  code {{
    font-family: Consolas, monospace;
    background: #e2e8f0;
    padding: 0.5px 3.5px;
    border-radius: 3px;
    font-size: 8.3pt;
  }}
  .footer-note {{
    margin-top: 10px;
    font-size: 8pt;
    color: #64748b;
    border-top: 1px solid #e2e8f0;
    padding-top: 5px;
    text-align: center;
  }}
</style>
</head>
<body>

<!-- KAPAK SAYFASI -->
<div class="cover-page">
  <img src="{cover_b64}" class="cover-bg" alt="SUBÜ Kapak">
  <div class="cover-term">2026 - 2027 | GÜZ</div>
  <div class="cover-title-wrap">
    <div class="cover-course">OPERASYONEL YAPAY ZEKÂ</div>
    <div class="cover-main">PROJE ÖDEVİ</div>
    <div class="cover-bar"></div>
  </div>
  <div class="cover-student">
    <div class="cover-student-hd">Öğrencinin</div>
    <table class="cover-info-table">
      <tr><td class="lbl">Adı Soyadı</td><td>: Arda KAYA</td></tr>
      <tr><td class="lbl">Programı</td><td>: Yapay Zekâ Operatörlüğü</td></tr>
      <tr><td class="lbl">Dersi</td><td>: Operasyonel Yapay Zekâ</td></tr>
      <tr><td class="lbl">Okul No</td><td>: 25370701017</td></tr>
    </table>
  </div>
</div>

<!-- SAYFA 1 (İçerik) -->
<div class="page">
  <div class="header-banner">
    <div class="header-uni">Sakarya Uygulamalı Bilimler Üniversitesi &bull; Bilişim Teknolojileri MYO &bull; Yapay Zekâ Operatörlüğü</div>
    <div class="header-title">Operasyonel Yapay Zekâ – Proje Ödevi Raporu</div>
    <div class="header-sub">2026–2027 Güz Dönemi &bull; Üç Veri Kümesinde Sınıflandırma ve Regresyon Modellerinin Karşılaştırmalı Analizi</div>
  </div>

  <h2>1. Çalışmanın Amacı ve Genel Metodoloji</h2>
  <p>
    Bu çalışmada, verilen üç farklı CSV veri kümesinin tamamı Python (<code>pandas</code>, <code>scikit-learn</code>) ile incelenmiş; ikisi ikili sınıflandırma ve biri regresyon olmak üzere toplam <strong>9 farklı model denemesi</strong> (her veri kümesinde 3 farklı algoritma ailesi) gerçekleştirilmiştir. Tüm deneylerde tekrarlanabilirlik için <code>random_state=42</code> sabitlenmiş ve veriler <strong>%80 eğitim / %20 test</strong> oranında bölünmüştür.
  </p>
  <ul>
    <li><strong>Veri Hazırlığı ve Sızıntı Önleme:</strong> Eksik değer ve yinelenen kayıt kontrolü yapılmıştır. Kategorik sütunlara <code>OneHotEncoder(drop="first")</code>, ölçeğe duyarlı modellere <code>StandardScaler</code> uygulanmıştır. Ön işleme adımları <code>sklearn.pipeline.Pipeline</code> içine alınarak yalnızca eğitim verisi üzerinden öğrenilmiştir.</li>
    <li><strong>Değerlendirme Yaklaşımı:</strong> Sınıflandırmada sınıf oranını korumak için <code>stratify=y</code> kullanılmış; Accuracy, Precision, Recall, F1-Skor ve ROC-AUC hesaplanmıştır. Regresyonda MAE, RMSE ve R² incelenmiştir. Tek bir bölünmeye bağlı şansı görmek için ayrıca 5-katlı çapraz doğrulama (CV5) skorları da raporlanmıştır.</li>
  </ul>

  <table>
    <thead>
      <tr>
        <th>Veri Kümesi</th>
        <th>Boyut</th>
        <th>Hedef Sütun</th>
        <th>Problem Türü</th>
        <th>En Başarılı Model (Test)</th>
        <th>Öne Çıkan Metrikler</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>1. Restoran Bahşiş Durumu</td>
        <td>244 &times; 7</td>
        <td><code>high_tip</code></td>
        <td>Sınıflandırma</td>
        <td>Lojistik Regresyon</td>
        <td>Acc: 0.6735 &bull; F1: 0.6364 &bull; AUC: 0.7239</td>
      </tr>
      <tr>
        <td>2. Firma Yatırım Tutarı</td>
        <td>220 &times; 3</td>
        <td><code>invest</code></td>
        <td>Regresyon</td>
        <td>Rastgele Orman Regresyonu</td>
        <td>MAE: 29.77 &bull; RMSE: 55.60 &bull; R²: 0.9478</td>
      </tr>
      <tr>
        <td>3. Okul Başarı Durumu</td>
        <td>303 &times; 9</td>
        <td><code>high_achievement</code></td>
        <td>Sınıflandırma</td>
        <td>KNN / Lojistik Regresyon</td>
        <td>Acc: 0.8852 &bull; F1: 0.8727 &bull; AUC: 0.9567</td>
      </tr>
    </tbody>
  </table>

  <h2>2. Veri Kümesi 1: Restoran Bahşiş Durumu (<code>O01_Restoran_Bahsis.csv</code>)</h2>
  <div class="kpi-grid">
    <div class="kpi-card"><div class="kpi-label">Satır / Sütun</div><div class="kpi-val">{d1['info']['rows']} &times; {d1['info']['cols']}</div></div>
    <div class="kpi-card"><div class="kpi-label">Eksik / Yinelenen</div><div class="kpi-val">{d1['info']['missing']} / {d1['info']['duplicates']}</div></div>
    <div class="kpi-card"><div class="kpi-label">Sınıf Dağılımı (0 / 1)</div><div class="kpi-val">{d1['target_counts']['0']} / {d1['target_counts']['1']}</div></div>
    <div class="kpi-card"><div class="kpi-label">Eğitim / Test</div><div class="kpi-val">{d1['train_size']} / {d1['test_size']}</div></div>
  </div>
  <p>
    Veri kümesinde 2 sayısal (<code>total_bill</code>, <code>size</code>) ve 4 kategorik (<code>sex</code>, <code>smoker</code>, <code>day</code>, <code>time</code>) girdi yer almaktadır. Hedef değişken <code>high_tip</code> dengeli sayılabilecek bir dağılıma sahiptir (%55.33 sıfır, %44.67 bir). Üç farklı algoritma ailesi denenmiştir: <strong>Lojistik Regresyon</strong>, <strong>Destek Vektör Makineleri (SVC - RBF)</strong> ve <strong>Rastgele Orman</strong>.
  </p>

  <table>
    <thead>
      <tr>
        <th>Algoritma</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-Skor</th><th>ROC-AUC</th><th>CV5-Acc</th>
      </tr>
    </thead>
    <tbody>
      {fmt_rows_cls(d1['results'])}
    </tbody>
  </table>

  <div class="fig-box">
    <img src="{fig1_b64}" alt="Veri Kümesi 1 Grafiği" style="max-height:132px;">
    <div class="fig-caption">Şekil 1: Veri Kümesi 1 için modellerin test metrikleri ve en iyi model olan Lojistik Regresyon'un hata matrisi.</div>
  </div>

  <div class="comment-box">
    <div class="comment-title">Değerlendirme ve Yorum (1. Veri Kümesi)</div>
    <p style="margin-bottom:0;">
      Test setinde <strong>Lojistik Regresyon</strong> (Accuracy: 0.6735, F1: 0.6364, ROC-AUC: 0.7239), Rastgele Orman (0.5918) ve SVC'ye (0.5510) kıyasla açık ara en iyi sonucu vermiştir. Bunun başlıca nedeni örneklem boyutunun küçük (244 satır, test 49 satır) ve insan bahşiş davranışındaki rastgele gürültünün yüksek olmasıdır. Özellikler içinde yalnızca <code>total_bill</code> ile <code>high_tip</code> arasında anlamlı sayılabilecek negatif bir doğrusal korelasyon (r = -0.236) vardır; kategorik değişkenlerin tekil etkisi çok düşüktür. Küçük ve gürültülü veri kümelerinde Rastgele Orman gibi esnek modeller eğitim gürültüsünü ezberlemeye (<em>overfitting</em>) eğilimliyken, Lojistik Regresyon düzenli doğrusal karar sınırı sayesinde daha iyi genelleme yapmıştır. 5-katlı çapraz doğrulamada üç modelin de %55.8–%58.2 bandında kalması, mevcut özniteliklerin bahşiş yüksekliğini açıklamada sınırlı bilgi taşıdığını doğrulamaktadır.
    </p>
  </div>
</div>

<!-- SAYFA 2 -->
<div class="page">
  <h2>3. Veri Kümesi 2: Firma Yatırım Tutarı (<code>O02_Firma_Yatirim_Tutari.csv</code>)</h2>
  <div class="kpi-grid">
    <div class="kpi-card"><div class="kpi-label">Satır / Sütun</div><div class="kpi-val">{d2['info']['rows']} &times; {d2['info']['cols']}</div></div>
    <div class="kpi-card"><div class="kpi-label">Eksik / Yinelenen</div><div class="kpi-val">{d2['info']['missing']} / {d2['info']['duplicates']}</div></div>
    <div class="kpi-card"><div class="kpi-label">invest Çarpıklığı</div><div class="kpi-val">{d2['skew_invest']:.2f} (Sağa Çarpık)</div></div>
    <div class="kpi-card"><div class="kpi-label">Eğitim / Test</div><div class="kpi-val">{d2['train_size']} / {d2['test_size']}</div></div>
  </div>
  <p>
    Bu regresyon veri kümesinde firmaların piyasa değeri (<code>value</code>) ve sermaye stoku (<code>capital</code>) kullanılarak yatırım tutarı (<code>invest</code>) tahmin edilmektedir. Eksik veri veya tekrar yoktur. İstatistiksel analizde <code>invest</code> değişkeninin medyanı 52.36 iken ortalamasının 133.31, maksimumunun ise 1486.70 olduğu ve kuvvetli sağa çarpıklık (skewness = 3.05) gösterdiği görülmüştür. Korelasyon açısından <code>value</code> (r = 0.8625) ve <code>capital</code> (r = 0.6756) hedef değişkenle güçlü pozitif ilişkilidir. Problemi karşılaştırmak için <strong>Doğrusal Regresyon</strong>, <strong>Rastgele Orman Regresyonu</strong> ve <strong>Gradyan Artırma Regresyonu</strong> seçilmiştir.
  </p>

  <table>
    <thead>
      <tr>
        <th>Algoritma</th><th>MAE</th><th>RMSE</th><th>R²</th><th>CV5-MAE</th><th>CV5-R²</th>
      </tr>
    </thead>
    <tbody>
      {fmt_rows_reg(d2['results'])}
    </tbody>
  </table>

  <div class="fig-box">
    <img src="{fig2_b64}" alt="Veri Kümesi 2 Grafiği" style="max-height:230px;">
    <div class="fig-caption">Şekil 2: Regresyon modellerinin MAE/RMSE hata karşılaştırması (sol) ve Rastgele Orman modelinin gerçek-tahmin uyumu (sağ).</div>
  </div>

  <div class="comment-box">
    <div class="comment-title">Değerlendirme ve Yorum (2. Veri Kümesi)</div>
    <p>
      Her üç yöntem de test kümesinde %93'ün üzerinde açıklayıcılık (R²) yakalamıştır; ancak <strong>Rastgele Orman Regresyonu</strong> hem ortalama mutlak hatayı (MAE: <strong>29.77</strong>) hem de büyük hataları cezalandıran karekök ortalama hatayı (RMSE: <strong>55.60</strong>) en düşük seviyeye indirerek <strong>R² = 0.9478</strong> ile birinci olmuştur. Gradyan Artırma Regresyonu (MAE: 34.62, R²: 0.9316) ikinci sırada yer alırken, Doğrusal Regresyon (MAE: 41.89, R²: 0.9306) en yüksek hatayı üretmiştir.
    </p>
    <p style="margin-bottom:0;">
      <strong>Neden böyle oldu?</strong> Doğrusal Regresyon tüm firma ölçekleri için tek bir küresel düzlem (sabit katsayılar) uydurur. Ancak veri kümesinde küçük firmalar (invest &lt; 100) ile dev firmalar (invest &gt; 600) arasında ölçek farkı ve doğrusal olmayan geçişler mevcuttur; tek bir doğru küçük firmalarda sabit terim kaynaklı yüksek MAE üretmektedir. Rastgele Orman ise girdi uzayını karar ağaçlarıyla küçük/orta/büyük firma bölgelerine ayırıp her bölgenin kendi ortalamasını tahmin ettiği için hem küçük firmalardaki hatayı (MAE: 41.89 &rarr; 29.77) düşürmüş hem de 5-katlı CV5-MAE'de (49.06 vs 57.75) en istikrarlı model olmuştur. Sağdaki saçılım grafiğinde de büyük yatırımlı uç noktalarda hafif bir altında tahmin (tree-averaging etkisi) gözlense de genel uyumun yüksekliği açıkça görülmektedir.
    </p>
  </div>
</div>

<!-- SAYFA 3 -->
<div class="page">
  <h2>4. Veri Kümesi 3: Okul Başarı Durumu (<code>O03_Okul_Basari.csv</code>)</h2>
  <div class="kpi-grid">
    <div class="kpi-card"><div class="kpi-label">Satır / Sütun</div><div class="kpi-val">{d3['info']['rows']} &times; {d3['info']['cols']}</div></div>
    <div class="kpi-card"><div class="kpi-label">Eksik / Yinelenen</div><div class="kpi-val">{d3['info']['missing']} / {d3['info']['duplicates']}</div></div>
    <div class="kpi-card"><div class="kpi-label">Sınıf Dağılımı (0 / 1)</div><div class="kpi-val">{d3['target_counts']['0']} / {d3['target_counts']['1']}</div></div>
    <div class="kpi-card"><div class="kpi-label">Eğitim / Test</div><div class="kpi-val">{d3['train_size']} / {d3['test_size']}</div></div>
  </div>
  <p>
    Okul başarı veri kümesinde 8 sayısal sosyoekonomik/kurumsal özellik (<code>LOWINC</code>, <code>AVYRSEXP</code>, <code>AVSALK</code>, <code>PERSPENK</code>, <code>PTRATIO</code>, <code>PCTAF</code>, <code>PCTCHRT</code>, <code>PCTYRRND</code>) ile <code>high_achievement</code> sınıfı tahmin edilmektedir. Değişken ölçekleri arasında büyük farklar bulunduğundan (ör. <code>PERSPENK</code> 2.9–6.9, <code>LOWINC</code> 0–92.3 aralığında) mesafe ve doğrusal modeller için <code>StandardScaler</code> uygulanması zorunludur. Korelasyon analizinde düşük gelirli öğrenci oranının (<code>LOWINC</code>, r = -0.685) başarıyı en güçlü biçimde aşağı çektiği, <code>PCTAF</code> (r = +0.358) ve öğretmen deneyiminin (<code>AVYRSEXP</code>, r = +0.246) ise pozitif katkı verdiği saptanmıştır.
  </p>

  <table>
    <thead>
      <tr>
        <th>Algoritma</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-Skor</th><th>ROC-AUC</th><th>CV5-Acc</th>
      </tr>
    </thead>
    <tbody>
      {fmt_rows_cls(d3['results'])}
    </tbody>
  </table>

  <div class="fig-box">
    <img src="{fig3_b64}" alt="Veri Kümesi 3 Grafiği" style="max-height:225px;">
    <div class="fig-caption">Şekil 3: Okul Başarı veri kümesi model metrikleri (sol) ve Rastgele Orman özellik önem sıralaması (sağ).</div>
  </div>

  <div class="comment-box">
    <div class="comment-title">Değerlendirme ve Yorum (3. Veri Kümesi)</div>
    <p>
      Seçilen üç farklı algoritma ailesi (<strong>K-En Yakın Komşu</strong>, <strong>Lojistik Regresyon</strong> ve <strong>Rastgele Orman</strong>) test setinde aynı yüksek doğruluk oranına (<strong>Accuracy = 0.8852</strong>; 61 test okulunun 54'ü doğru) ulaşmıştır. Ancak ikincil metrikler önemli farklar göstermektedir: <strong>KNN</strong> en yüksek Recall (0.8571) sayesinde F1-Skorunda (<strong>0.8727</strong>) öne çıkarken, <strong>Lojistik Regresyon</strong> <strong>0.9567 ROC-AUC</strong> ve 0.9200 Precision ile olasılık sıralamasında zirvededir. 5-katlı çapraz doğrulamada ise Rastgele Orman (%83.81) ve Lojistik Regresyon (%82.84) daha kararlıdır.
    </p>
    <p style="margin-bottom:0;">
      <strong>Neden böyle oldu?</strong> Sağdaki özellik önem grafiği başarının ana belirleyicisinin tek başına <strong>%40.3 önem</strong> ile <code>LOWINC</code> (düşük gelir oranı), ardından <code>PCTAF</code> (%15.2) ve <code>AVYRSEXP</code> (%11.7) olduğunu göstermektedir. Hedef sınıflar bu değişkenler boyunca düzenli ve büyük ölçüde doğrusal/monoton bir ayrım oluşturduğu için, ölçeklendirilmiş uzayda hem doğrusal sınır (Lojistik Regresyon) hem yerel komşuluk (KNN) hem de ağaç topluluğu (Rastgele Orman) yüksek başarı sağlamıştır. Yüksek ROC-AUC (0.9567), Lojistik Regresyonun okulları başarı olasılığına göre ayırmada çok tutarlı olduğunu kanıtlamaktadır.
    </p>
  </div>
</div>

<!-- SAYFA 4 -->
<div class="page">
  <h2>5. Veri Kümeleri Arası Genel Karşılaştırma ve Çıkarımlar</h2>
  <p>
    Üç veri kümesi üzerinde yürütülen toplam 9 model denemesi, tek bir "her zaman en iyi" algoritma olmadığını; model başarısının veri boyutu, sinyal-gürültü oranı, hedef dağılımı ve özellik ölçekleriyle doğrudan ilişkili olduğunu açıkça ortaya koymuştur:
  </p>

  <div class="two-col">
    <div class="comment-box" style="margin-top:0;">
      <div class="comment-title">1) Veri Boyutu ve Karmaşıklık Dengesi</div>
      <p style="margin-bottom:0;">
        <strong>Veri Kümesi 1</strong>'de (244 satır, düşük korelasyonlar) yüksek esnekliğe sahip Rastgele Orman ve RBF-SVC eğitim verisindeki gürültüye uyum sağlayıp testte gerilerken, daha basit ve düzenli bir yapı sunan <strong>Lojistik Regresyon</strong> en yüksek F1 (0.6364) ve ROC-AUC (0.7239) skorunu elde etmiştir.
      </p>
    </div>
    <div class="comment-box" style="margin-top:0;">
      <div class="comment-title">2) Çarpık Dağılım ve Doğrusal Olmayan Yapı</div>
      <p style="margin-bottom:0;">
        <strong>Veri Kümesi 2</strong>'de (<code>invest</code> çarpıklığı 3.05) doğrusal regresyon yüksek R² (0.9306) verse de küçük ölçekli firmalarda sapma üretmiştir. <strong>Rastgele Orman Regresyonu</strong> veri uzayını bölgesel parçalara bölerek MAE'yi 41.89'dan 29.77'ye düşürmüş ve en iyi R² (0.9478) değerine ulaşmıştır.
      </p>
    </div>
  </div>

  <div class="two-col" style="margin-top:8px;">
    <div class="comment-box" style="margin-top:0;">
      <div class="comment-title">3) Ölçeklendirme ve Güçlü Ayırt Ediciler</div>
      <p style="margin-bottom:0;">
        <strong>Veri Kümesi 3</strong>'te <code>LOWINC</code> (r = -0.685) gibi güçlü bir ayırt edici bulunduğundan tüm algoritmalar %88.52 doğruluk yakalamıştır. Ancak bu başarının <strong>KNN</strong> ve <strong>Lojistik Regresyon</strong> tarafında elde edilebilmesi için farklı aralıklardaki özelliklerin <code>StandardScaler</code> ile ölçeklenmesi kritik rol oynamıştır.
      </p>
    </div>
    <div class="comment-box" style="margin-top:0;">
      <div class="comment-title">4) Tek Metrikle Yetinmemek ve CV Kontrolü</div>
      <p style="margin-bottom:0;">
        Veri Kümesi 3'te üç modelin Accuracy değeri birebir aynı (0.8852) iken, <strong>F1-Skor</strong> (KNN: 0.8727) ve <strong>ROC-AUC</strong> (LR: 0.9567) modellerin farklı yönlerini (duyarlılık vs olasılık sıralaması) ayırt etmemizi sağlamıştır. 5-katlı CV ise küçük test setlerindeki varyansı görünür kılmıştır.
      </p>
    </div>
  </div>

  <h2>6. Kullanılan Yaklaşım, Kod Yapısı ve Teslim Özeti</h2>
  <table>
    <thead>
      <tr>
        <th>Aşama</th>
        <th>Uygulanan Yöntem / Araç</th>
        <th>Amaç ve Ödevdeki Rolü</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Veri Yükleme &amp; EDA</td>
        <td><code>pandas</code> (<code>shape</code>, <code>isnull</code>, <code>duplicated</code>, <code>corr</code>)</td>
        <td>Tüm satır/sütunların, veri tiplerinin ve hedef dağılımlarının incelenmesi</td>
      </tr>
      <tr>
        <td>Ön İşleme &amp; Pipeline</td>
        <td><code>ColumnTransformer</code>, <code>OneHotEncoder</code>, <code>StandardScaler</code></td>
        <td>Kategorik kodlama, ölçek eşitleme ve eğitim/test veri sızıntısının önlenmesi</td>
      </tr>
      <tr>
        <td>Eğitim / Test Ayrımı</td>
        <td><code>train_test_split(test_size=0.20, random_state=42)</code></td>
        <td>%80 eğitim / %20 test ayrımı; sınıflandırmada sınıf oranı için <code>stratify=y</code></td>
      </tr>
      <tr>
        <td>Modelleme (9+ Model)</td>
        <td>LR, SVC, KNN, RF (Sınıflandırma) &bull; LinReg, RF, GB (Regresyon)</td>
        <td>Her veri kümesinde 3 farklı algoritma ailesinin <code>fit()</code> ve <code>predict()</code> ile denenmesi</td>
      </tr>
      <tr>
        <td>Teslim Dosyaları</td>
        <td><code>Operasyonel_YZ_Odev.ipynb</code>, <code>operasyonel_yz_odev.py</code>, PDF</td>
        <td>Hem Colab/Jupyter hem VS Code için açıklamalı çalışan kod ve tek PDF rapor</td>
      </tr>
    </tbody>
  </table>

  <h3>Sonuç</h3>
  <p>
    Çalışma sonucunda üç veri kümesi için belirlenen tüm hedefler başarıyla modellenmiş, çalışan ve açıklamalı Python/Colab kodları üretilmiş ve sonuçlar çoklu metriklerle değerlendirilmiştir. Özellikle küçük örneklemlerde model karmaşıklığının kontrollü tutulması, regresyon problemlerinde hata metriklerinin (MAE ve RMSE) birlikte yorumlanması ve sınıflandırmada olasılık kalibrasyonu (ROC-AUC) ile F1 dengesinin gözetilmesi gerektiği deneysel olarak gösterilmiştir.
  </p>

  <div class="footer-note">
    Arda KAYA (25370701017) &bull; Yapay Zekâ Operatörlüğü Programı &bull; Operasyonel Yapay Zekâ Proje Ödevi &bull; 2026–2027 Güz
  </div>
</div>

</body>
</html>
"""

html_path = BASE_DIR / "report.html"
html_path.write_text(html_content, encoding="utf-8")
print(f"HTML raporu oluşturuldu: {html_path}")

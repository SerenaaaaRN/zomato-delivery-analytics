# Zomato Delivery Operations Analytics

Analisis end-to-end studi kasus **From Data to Insight: Exploratory Data Analysis for Decision Making** —
berkaitan dengan operasi pengiriman restoran (dataset Zomato Delivery Operations Analytics).

## Deskripsi

Notebook `notebooks/ML_Duhairillah.ipynb` menjelaskan alur kerja: landasan teori, load & understand,
data audit (missing value, duplikat, GPS invalid, format waktu), cleaning/wrangling, feature
engineering, EDA dengan visualisasi, menjawab dua pertanyaan bisnis, dan pemodelan regresi
bawah -> atas (baseline -> RandomizedSearchCV (RF/HGB) -> StackingRegressor), dilengkapi
permutation importance. Dashboard Streamlit (`app/dashboard.py`) menampilkan visualisasi
utama, ringkasan insight, dan prediksi interaktif menggunakan model yang disimpan di
`app/model.joblib`.

## Dataset

- Sumber: Zomato Delivery Operations Analytics Dataset (Kaggle)
- File lokal: `data/Zomato Dataset.csv` (45.584 baris x 20 kolom, ~6 MB)
- Target: `Time_taken (min)` (menit)

## Struktur file

```
notebooks/ML_Duhairillah.ipynb  # notebook utama (sudah ter-execute)
app/dashboard.py                # Streamlit dashboard
app/config.py                   # konfigurasi path dan daftar fitur
app/data_prep.py                # pembersihan data dan feature engineering
app/model.joblib                # pipeline + model HistGradientBoosting (ringan ~0,1 MB)
main.py                         # entry point -> menjalankan dashboard Streamlit
requirements.txt                # dependensi (digenerate dari uv export)
pyproject.toml / uv.lock        # dikelola dengan uv
data/Zomato Dataset.csv
```

## Instalasi

Sediakan Python 3.12+ lalu jalankan dari root repo:

```bash
uv sync
```

## Menjalankan dashboard

```bash
uv run python main.py
```

atau langsung:

```bash
uv run streamlit run app/dashboard.py
```

Dashboard menyediakan filter kota, kepadatan lalu lintas, cuaca, rentang jarak, KPI ringkasan,
visualisasi EDA, dan form prediksi waktu pengiriman.

## Hasil singkat (insight)

- 45.584 baris -> 41.944 baris setelah dibuang 3.640 baris dengan sentinel GPS `(0,0)`.
- Masalah ditemukan: literal `"NaN "` di 8 kolom, format waktu tidak standar (`0.375`, jam `>= 24`),
  typo `Metropolitian`, 431 outlier jarak (>100 km).
- Tidak ditemukan: duplikat (0 baris).
- Target: rata-rata 26,3 menit; P90 = 40 menit; ~8,9% order di atas ambang keterlambatan.
- Baseline -> tuning -> stacking menunjukkan model non-linear (R2 ~ 0,82) jauh mengungguli linear (R2 ~ 0,58).
- Faktor dominan (konsisten EDA, permutation importance, dan analisis hubungan jarak-waktu):
  jumlah *multiple deliveries*, jarak, kondisi kendaraan, rating/usia kurir, kepadatan lalu lintas.
- Segmen paling lambat: traffic **Jam** + jarak **jauh** (rata-rata sekitar 33,5 menit).

## Lampiran

- Notebook: `notebooks/ML_Duhairillah.ipynb`
- Dashboard: `app/dashboard.py`

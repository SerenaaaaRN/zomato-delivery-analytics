import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from config import MODEL_PATH, TARGET
from data_prep import load_clean_data

st.set_page_config(page_title="Zomato Delivery Operations Analytics", layout="wide")
st.title("Zomato Delivery Operations Analytics")
st.caption(
    "Dashboard ringkas studi kasus: EDA visual + prediksi "
    "menggunakan pipeline/model dari notebook."
)


@st.cache_resource
def load_model():
    blob = joblib.load(MODEL_PATH)
    return (
        blob["pipeline"],
        blob["features"],
        blob["target"],
        blob["model_name"],
        blob["metrics"],
    )


try:
    pipeline, model_features, model_target, model_name, model_metrics = load_model()
except FileNotFoundError:
    pipeline, model_features, model_target, model_name, model_metrics = (None,) * 5

df_all = load_clean_data()
target = model_target if model_target is not None else TARGET


def apply_filters(df, city_sel, traffic_sel, weather_sel, dist_lo, dist_hi):
    df = df.copy()
    if city_sel != "Semua":
        df = df[df["City"] == city_sel]
    if traffic_sel != "Semua":
        df = df[df["Road_traffic_density"] == traffic_sel]
    if weather_sel != "Semua":
        df = df[df["Weather_conditions"] == weather_sel]
    df = df[(df["distance_km"] >= dist_lo) & (df["distance_km"] <= dist_hi)]
    return df


def render_kpis(df_f, df_all):
    col1, col2, col3, col4 = st.columns(4)
    y = df_f[target]
    col1.metric("Total order", f"{len(df_f)}", delta=f"({len(df_all)} total)")
    if len(y) > 0:
        col2.metric("Rata-rata waktu (mnt)", f"{y.mean():.1f}")
        col3.metric("Median waktu (mnt)", f"{y.median():.1f}")
        col4.metric("Order lambat (>40 mnt)", f"{(y > 40).mean() * 100:.1f}%")
    if model_metrics is not None:
        st.markdown(
            f"**Model deployment:** `{model_name}` | "
            f"R² = {model_metrics.get('R2', float('nan')):.3f} | "
            f"RMSE = {model_metrics.get('RMSE', float('nan')):.2f} | "
            f"MAE = {model_metrics.get('MAE', float('nan')):.2f}"
        )


def render_histograms(df_f):
    if len(df_f) == 0:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    y_f = df_f[target]
    ax.hist(y_f, bins=25, color="#2a9d8f", edgecolor="black")
    ax.axvline(y_f.mean(), color="#e76f51", linestyle="--")
    ax.set(
        title="Distribusi Waktu Pengiriman (tersaring sesuai filter)",
        xlabel="Menit",
        ylabel="Jumlah order",
    )
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    present = [
        c
        for c in traffic_opts
        if c in set(df_f["Road_traffic_density"].dropna().unique())
    ]
    series_pairs = [
        (c, df_f.loc[df_f["Road_traffic_density"] == c, target].dropna().values)
        for c in present
    ]
    series_pairs = [(c, s) for c, s in series_pairs if len(s) > 0]
    if series_pairs:
        ax.boxplot(
            [s for _, s in series_pairs],
            tick_labels=[c for c, _ in series_pairs],
        )
    ax.set(title="Waktu Pengiriman per Kepadatan Lalu Lintas", ylabel="Menit")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_category_means(df_f):
    st.markdown("**Rata-rata waktu menurut kategori**")
    for c in ["Road_traffic_density", "Weather_conditions", "Type_of_vehicle", "City"]:
        g = df_f.groupby(c, dropna=False)[target].mean().sort_values(ascending=False)
        st.markdown(
            f"- **{c}** (tertinggi dulu): "
            + ", ".join(f"{k}:{v:.1f}" for k, v in g.head(3).items())
        )


def render_prediction():
    defaults = df_all.iloc[0]

    def val(c, fallback):
        if c in defaults.index and pd.notna(defaults[c]):
            return defaults[c]
        return fallback

    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input(
            "Usia Delivery Person",
            min_value=18,
            max_value=60,
            value=int(defaults["Delivery_person_Age"])
            if pd.notna(defaults["Delivery_person_Age"])
            else 25,
        )
        rating = st.number_input(
            "Rating",
            min_value=0.0,
            max_value=5.0,
            value=float(defaults["Delivery_person_Ratings"])
            if pd.notna(defaults["Delivery_person_Ratings"])
            else 3.5,
            step=0.1,
        )
        vcond = st.selectbox(
            "Kondisi kendaraan",
            [0, 1, 2, 3],
            index=int(defaults["Vehicle_condition"])
            if pd.notna(defaults["Vehicle_condition"])
            else 1,
        )
        multi = st.selectbox(
            "Jumlah pengiriman bersamaan",
            [0, 1, 2, 3],
            index=int(defaults["multiple_deliveries"])
            if pd.notna(defaults["multiple_deliveries"])
            else 0,
        )
        dist = st.number_input(
            "Jarak (km)",
            min_value=0.0,
            value=float(defaults["distance_km"])
            if pd.notna(defaults["distance_km"])
            else 10.0,
            step=1.0,
        )
    with c2:
        weather = st.selectbox(
            "Cuaca", sorted(df_all["Weather_conditions"].dropna().unique())
        )
        traffic = st.selectbox(
            "Traffic", sorted(df_all["Road_traffic_density"].dropna().unique())
        )
        vehicle = st.selectbox(
            "Tipe kendaraan", sorted(df_all["Type_of_vehicle"].dropna().unique())
        )
        city = st.selectbox("Kota", sorted(df_all["City"].dropna().unique()))

    row = pd.DataFrame(
        [
            {
                "Delivery_person_Age": age,
                "Delivery_person_Ratings": rating,
                "Vehicle_condition": vcond,
                "multiple_deliveries": multi,
                "distance_km": dist,
                "prep_time_min": val("prep_time_min", 30.0),
                "order_hour": val("order_hour", 12),
                "order_dow": val("order_dow", 0),
                "order_month": val("order_month", 1),
                "Weather_conditions": weather,
                "Road_traffic_density": traffic,
                "Type_of_order": val("Type_of_order", "Snack"),
                "Type_of_vehicle": vehicle,
                "Festival": val("Festival", "No"),
                "City": city,
            }
        ]
    )
    try:
        pred = pipeline.predict(row[list(model_features)])[0]
        st.markdown(f"**Prediksi waktu pengiriman: {pred:.1f} menit**")
    except Exception as e:
        st.warning(f"Gagal membuat prediksi: {e}")


st.sidebar.header("Filter Data")
city_opts = sorted(df_all["City"].dropna().unique())
traffic_opts = sorted(df_all["Road_traffic_density"].dropna().unique())
weather_opts = sorted(df_all["Weather_conditions"].dropna().unique())
distance_max = float(df_all["distance_km"].max())

city_sel = st.sidebar.selectbox("Kota", ["Semua"] + city_opts)
traffic_sel = st.sidebar.selectbox("Kepadatan lalu lintas", ["Semua"] + traffic_opts)
weather_sel = st.sidebar.selectbox("Kondisi cuaca", ["Semua"] + weather_opts)

dist_lo, dist_hi = st.sidebar.slider(
    "Rentang jarak (km)", 0.0, distance_max, (0.0, distance_max)
)

df_f = apply_filters(df_all, city_sel, traffic_sel, weather_sel, dist_lo, dist_hi)

st.subheader("Ringkasan")
render_kpis(df_f, df_all)

st.subheader("Visualisasi EDA")
render_histograms(df_f)
render_category_means(df_f)

st.subheader("Prediksi Waktu Pengiriman")
if pipeline is None:
    st.warning(
        "Model belum tersedia. Jalankan notebook terlebih dahulu untuk menghasilkan `app/model.joblib`."
    )
else:
    render_prediction()

st.markdown(
    """
    ---
    **Insight ringkasan:**
    - Order paling lama terjadi pada kombinasi traffic **Jam** + jarak **jauh** (±33,5 menit), sementara
      traffic **Low** cenderung cepat (±21,3 menit).
    - Faktor operasional terkuat: jumlah *multiple deliveries*, jarak, kondisi kendaraan, rating/usia kurir,
      dan traffic — sesuai konfirmasi permutation importance di notebook.
    - Rekomendasi: tambah kapasitas kurir di koridor padat, pecah batch zona jarak ekstrem,
      batasi *multiple deliveries* saat jam sibuk/festival.
    """
)

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from config import DATA_PATH, TARGET


def to_minutes(value):
    if pd.isna(value) or str(value).strip() in ("", "nan", "NaN", "None"):
        return np.nan
    s = str(value).strip()
    if ":" in s:
        parts = s.split(":")
        try:
            h, m = int(parts[0]), int(parts[1])
            sec = float(parts[2]) if len(parts) > 2 else 0.0
        except ValueError:
            return np.nan
    else:
        try:
            frac = float(s)
        except ValueError:
            return np.nan
        total = round(frac * 24 * 60)
        h, m, sec = total // 60, total % 60, 0.0
    if h >= 24:
        h -= 24
    return h * 60 + m + sec / 60


def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


@st.cache_data
def load_clean_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, skipinitialspace=True)
    df = df.map(lambda x: x.strip() if isinstance(x, str) else x)
    df = df.replace(r"^(?i:nan|null|none)$", np.nan, regex=True)

    num_cols = [
        "Delivery_person_Age",
        "Delivery_person_Ratings",
        "Vehicle_condition",
        "multiple_deliveries",
        "Time_taken (min)",
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    lat_cols = [
        "Restaurant_latitude",
        "Restaurant_longitude",
        "Delivery_location_latitude",
        "Delivery_location_longitude",
    ]
    for c in lat_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["Order_Date"] = pd.to_datetime(
        df["Order_Date"], format="%d-%m-%Y", errors="coerce"
    )

    for c in ["Time_Orderd", "Time_Order_picked"]:
        df[c + "_min"] = df[c].map(to_minutes)

    df["prep_time_min"] = (df["Time_Order_picked_min"] - df["Time_Orderd_min"]) % 1440
    df.loc[~df["prep_time_min"].between(0, 120), "prep_time_min"] = np.nan

    df["City"] = df["City"].replace({"Metropolitian": "Metropolitan"})

    df = df[(df["Restaurant_latitude"] != 0) | (df["Restaurant_longitude"] != 0)].copy()

    d = haversine(
        df["Restaurant_latitude"],
        df["Restaurant_longitude"],
        df["Delivery_location_latitude"],
        df["Delivery_location_longitude"],
    )
    df["distance_km"] = d.where(d.notna() & (d <= 100.0))

    df["order_hour"] = df["Time_Orderd_min"] // 60
    df["order_dow"] = df["Order_Date"].dt.dayofweek
    df["order_month"] = df["Order_Date"].dt.month
    df["is_late"] = (df[TARGET] > df[TARGET].quantile(0.90)).astype(int)
    return df

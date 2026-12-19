from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "Zomato Dataset.csv"
MODEL_PATH = ROOT / "app" / "model.joblib"

TARGET = "Time_taken (min)"

NUMERIC = [
    "Delivery_person_Age",
    "Delivery_person_Ratings",
    "Vehicle_condition",
    "multiple_deliveries",
    "distance_km",
    "prep_time_min",
    "order_hour",
    "order_dow",
    "order_month",
]

CATEGORICAL = [
    "Weather_conditions",
    "Road_traffic_density",
    "Type_of_order",
    "Type_of_vehicle",
    "Festival",
    "City",
]

FEATURES = NUMERIC + CATEGORICAL

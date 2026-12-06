"""Read and validate immutable source data."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
VEGETABLES = ("Beans", "Brinjal", "Cabbage", "Carrot", "Pumpkin", "Snake gourd", "Tomato")
WEATHER_COLUMNS = ("temperature_mean_c", "temperature_max_c", "temperature_min_c", "precipitation_mm")


def checksums():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(RAW.glob("*.csv"))}


def load_sources():
    prices = pd.read_csv(RAW / "prices.csv")
    weather = pd.read_csv(RAW / "historical_weather.csv")
    mapping = pd.read_csv(RAW / "crop_district_mapping.csv")
    if set(prices.columns) != {"date", "vegetable", "price_lkr_kg"}:
        raise ValueError("Unexpected price columns")
    if set(prices.vegetable) != set(VEGETABLES):
        raise ValueError("The price file must contain exactly the seven supported vegetables")
    for name, frame in [("price", prices), ("weather", weather)]:
        try:
            frame["date"] = pd.to_datetime(frame.date, format="%Y-%m-%d", errors="raise")
        except Exception as exc:
            raise ValueError(f"Invalid {name} date; expected YYYY-MM-DD") from exc
    if prices[["date", "vegetable"]].duplicated().any() or prices.isna().any().any():
        raise ValueError("Duplicate or missing price records")
    if not np.isfinite(prices.price_lkr_kg).all() or (prices.price_lkr_kg <= 0).any():
        raise ValueError("Prices must be positive and finite")
    if weather[["date", "district"]].duplicated().any() or weather.isna().any().any():
        raise ValueError("Duplicate or missing historical weather records")
    for col in WEATHER_COLUMNS:
        if col not in weather or not np.isfinite(weather[col]).all():
            raise ValueError(f"Invalid historical weather: {col}")
    if ((weather.temperature_min_c > weather.temperature_mean_c) |
        (weather.temperature_mean_c > weather.temperature_max_c) |
        (weather.precipitation_mm < 0)).any():
        raise ValueError("Invalid historical temperature relationship or rainfall")
    district_count = weather.district.nunique()
    if district_count != 9 or (weather.groupby("date").district.nunique() != 9).any():
        raise ValueError("Historical weather must contain all nine districts on each recorded date")
    if mapping[["vegetable", "district"]].duplicated().any():
        raise ValueError("Duplicate crop-district mapping")
    if set(mapping.vegetable) != set(VEGETABLES) or not set(mapping.district).issubset(set(weather.district)):
        raise ValueError("Invalid crop-district mapping")
    return prices.sort_values(["vegetable", "date"]), weather, mapping

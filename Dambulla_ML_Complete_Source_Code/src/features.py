"""Shared training and inference features. No future market prices are used."""
import numpy as np
import pandas as pd

BASE_FEATURES = ["vegetable", "price_lkr_kg", "horizon", "origin_dow", "target_dow", "month_sin", "month_cos", "year"]
WEATHER_FEATURES = ["rain_cumulative_mm", "rain_target_mm", "temperature_mean_c"]


def calendar_features(vegetable, price, origin, horizon):
    origin = pd.Timestamp(origin)
    target = origin + pd.Timedelta(days=horizon)
    angle = 2 * np.pi * (target.day_of_year / 365.25)
    return dict(vegetable=vegetable, price_lkr_kg=float(price), horizon=horizon,
                origin_dow=origin.day_of_week, target_dow=target.day_of_week,
                month_sin=float(np.sin(angle)), month_cos=float(np.cos(angle)), year=target.year)


def daily_crop_weather(weather, mapping):
    joined = weather.merge(mapping[["vegetable", "district"]], on="district", how="inner", validate="many_to_many")
    counts = mapping.groupby("vegetable").district.nunique().rename("expected")
    daily = joined.groupby(["vegetable", "date"], as_index=False).agg(
        rain_target_mm=("precipitation_mm", "mean"),
        temperature_mean_c=("temperature_mean_c", "mean"),
        districts=("district", "nunique"))
    daily = daily.merge(counts, on="vegetable")
    return daily[daily.districts == daily.expected].drop(columns=["districts", "expected"])


def build_panel(prices, weather, mapping):
    """Only real target observations at exact calendar horizons enter the panel."""
    target_prices = prices.rename(columns={"date": "target_date", "price_lkr_kg": "target_price"})
    daily = daily_crop_weather(weather, mapping)
    rows = []
    for horizon in range(1, 8):
        part = prices.copy().rename(columns={"date": "origin_date"})
        part["horizon"] = horizon
        part["target_date"] = part.origin_date + pd.Timedelta(days=horizon)
        part = part.merge(target_prices, on=["vegetable", "target_date"], how="inner", validate="one_to_one")
        part["origin_dow"] = part.origin_date.dt.day_of_week
        part["target_dow"] = part.target_date.dt.day_of_week
        angle = 2 * np.pi * part.target_date.dt.day_of_year / 365.25
        part["month_sin"], part["month_cos"] = np.sin(angle), np.cos(angle)
        part["year"] = part.target_date.dt.year
        # Rolling windows end on the target day and start exactly after origin.
        weather_part = daily.copy().sort_values(["vegetable", "date"])
        weather_part["rain_cumulative_mm"] = weather_part.groupby("vegetable").rain_target_mm.transform(
            lambda s: s.rolling(horizon, min_periods=horizon).sum())
        weather_part["temperature_mean_c"] = weather_part.groupby("vegetable").temperature_mean_c.transform(
            lambda s: s.rolling(horizon, min_periods=horizon).mean())
        first_date = weather_part.groupby("vegetable").date.shift(horizon-1)
        consecutive = (weather_part.date - first_date).dt.days == horizon-1
        weather_part.loc[~consecutive, WEATHER_FEATURES] = np.nan
        weather_part = weather_part.rename(columns={"date": "target_date"})
        part = part.merge(weather_part[["vegetable", "target_date", *WEATHER_FEATURES]],
                          on=["vegetable", "target_date"], how="left", validate="many_to_one")
        rows.append(part)
    panel = pd.concat(rows, ignore_index=True).sort_values(["origin_date", "vegetable", "horizon"])
    return panel.reset_index(drop=True)


def inference_features(vegetable, price, origin, forecast, mapping):
    daily = daily_crop_weather(forecast, mapping)
    crop = daily[daily.vegetable == vegetable].sort_values("date")
    expected = pd.date_range(pd.Timestamp(origin) + pd.Timedelta(days=1), periods=7)
    if not pd.DatetimeIndex(crop.date).equals(expected):
        raise ValueError("Mapped district weather is incomplete for this vegetable")
    rows = []
    for h in range(1, 8):
        row = calendar_features(vegetable, price, origin, h)
        row.update(rain_cumulative_mm=float(crop.rain_target_mm.iloc[:h].sum()),
                   rain_target_mm=float(crop.rain_target_mm.iloc[h-1]),
                   temperature_mean_c=float(crop.temperature_mean_c.iloc[:h].mean()))
        rows.append(row)
    return pd.DataFrame(rows)

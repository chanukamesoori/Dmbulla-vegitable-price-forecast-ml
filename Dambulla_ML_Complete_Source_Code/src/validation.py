"""Validate uploaded forecast CSV without modifying ambiguous values."""
import csv
import io
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from .data import WEATHER_COLUMNS

FORECAST_COLUMNS = ("date", "district", *WEATHER_COLUMNS)


class ForecastValidationError(ValueError):
    pass


def validate_forecast(file_or_bytes, observation_date, districts):
    try:
        raw = file_or_bytes if isinstance(file_or_bytes, bytes) else file_or_bytes.read(100_001)
        if len(raw) > 100_000:
            raise ForecastValidationError("Use a forecast CSV smaller than 100 KB.")
        content = raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw
        records = list(csv.reader(io.StringIO(content), strict=True))
        if not records or any(len(row) != len(FORECAST_COLUMNS) for row in records):
            raise ForecastValidationError("Use exactly six columns on every CSV row, including the header.")
        df = pd.DataFrame(records[1:], columns=records[0]).replace("", np.nan)
    except ForecastValidationError:
        raise
    except (UnicodeError, csv.Error) as exc:
        raise ForecastValidationError("Save the template as a UTF-8 comma-separated CSV and upload it again.") from exc
    if set(df.columns) != set(FORECAST_COLUMNS):
        raise ForecastValidationError("CSV columns must be: " + ", ".join(FORECAST_COLUMNS))
    if len(df) != 63:
        raise ForecastValidationError(f"Expected 63 district-day rows; found {len(df)}.")
    if df[list(FORECAST_COLUMNS)].isna().any().any():
        raise ForecastValidationError("Every date, district, temperature and rainfall value is required.")
    try:
        df["date"] = pd.to_datetime(df.date, format="%Y-%m-%d", errors="raise")
    except Exception as exc:
        raise ForecastValidationError("Dates must use YYYY-MM-DD and be real calendar dates.") from exc
    origin = observed_date(observation_date)
    expected_dates = pd.date_range(origin + pd.Timedelta(days=1), periods=7)
    if set(df.date) != set(expected_dates):
        raise ForecastValidationError(f"Forecast dates must run from {expected_dates[0].date()} through {expected_dates[-1].date()}.")
    if set(df.district) != set(districts):
        missing = sorted(set(districts) - set(df.district))
        extra = sorted(set(df.district) - set(districts))
        raise ForecastValidationError(f"District mismatch. Missing: {missing or 'none'}; unexpected: {extra or 'none'}.")
    if df[["date", "district"]].duplicated().any():
        raise ForecastValidationError("The CSV contains duplicate district-date combinations.")
    for col in WEATHER_COLUMNS:
        try:
            df[col] = pd.to_numeric(df[col], errors="raise")
        except Exception as exc:
            raise ForecastValidationError(f"{col} must contain numeric values in the specified units.") from exc
        if not np.isfinite(df[col]).all():
            raise ForecastValidationError(f"{col} must contain only finite values.")
    if ((df.temperature_min_c > df.temperature_mean_c) |
        (df.temperature_mean_c > df.temperature_max_c)).any():
        raise ForecastValidationError("Each row must satisfy minimum ≤ mean ≤ maximum temperature.")
    if ((df.temperature_min_c < -20) | (df.temperature_max_c > 60) |
        (df.precipitation_mm < 0) | (df.precipitation_mm > 1000)).any():
        raise ForecastValidationError("Temperatures must be in °C (-20 to 60) and daily precipitation in mm (0 to 1000). Check units.")
    return df.sort_values(["date", "district"]).reset_index(drop=True)


def observed_date(value):
    try:
        origin = pd.Timestamp(value)
        if pd.isna(origin) or origin.tz is not None or origin != origin.normalize():
            raise ValueError
        if origin.date() > datetime.now(ZoneInfo("Asia/Colombo")).date():
            raise ValueError
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Enter an observed price date on or before today in Sri Lanka.") from exc
    return origin

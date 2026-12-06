"""Deterministic artifact loading and seven-day inference."""
from .validation import observed_date
import joblib
import numpy as np
import pandas as pd
from .data import ROOT, VEGETABLES
from .features import inference_features, BASE_FEATURES, WEATHER_FEATURES
from .train import predict_prices


def load_artifact(name):
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError("Invalid model name")
    path = ROOT / "models" / f"{name}.joblib"
    if not path.is_file():
        raise FileNotFoundError(f"Trained model is missing: {path.name}. Run python -m src.train.")
    try:
        artifact = joblib.load(path)
    except Exception as exc:
        raise RuntimeError(f"Could not load {path.name}. Retrain the project model.") from exc
    if not isinstance(artifact, dict) or not {"model", "features", "name"}.issubset(artifact):
        raise RuntimeError(f"Invalid model artifact: {path.name}")
    expected = BASE_FEATURES + (WEATHER_FEATURES if name == "weather_catboost" else [])
    if artifact["name"] != name or artifact["features"] != expected or not callable(getattr(artifact["model"], "predict", None)):
        raise RuntimeError(f"Incompatible model artifact: {path.name}")
    return artifact


def predict(vegetable, current_price, observation_date, forecast, mapping, operational_name, model_loader=load_artifact):
    observation_date = observed_date(observation_date)
    if not isinstance(current_price, (int, float, np.number)) or isinstance(current_price, bool):
        raise ValueError("Enter a positive numeric price in LKR/kg.")
    if vegetable not in VEGETABLES or not np.isfinite(current_price) or current_price <= 0:
        raise ValueError("Choose a supported vegetable and a positive finite current price.")
    features = inference_features(vegetable, current_price, observation_date, forecast, mapping)
    if operational_name == "persistence":
        primary = np.repeat(current_price, 7)
    else:
        artifact = model_loader(operational_name)
        primary = predict_prices(artifact["model"], features, artifact["features"])
    result = pd.DataFrame({
        "date": pd.date_range(pd.Timestamp(observation_date) + pd.Timedelta(days=1), periods=7),
        "day": np.arange(1, 8), "predicted_price_lkr_kg": primary,
    })
    result["change_vs_current_pct"] = (result.predicted_price_lkr_kg/current_price - 1)*100
    result["daily_change_pct"] = result.predicted_price_lkr_kg.pct_change().mul(100)
    result.loc[0, "daily_change_pct"] = result.loc[0, "change_vs_current_pct"]
    try:
        experiment = model_loader("weather_catboost")
        scenario = predict_prices(experiment["model"], features, experiment["features"])
        result["realized_weather_scenario_lkr_kg"] = scenario
    except (FileNotFoundError, RuntimeError, ValueError):
        # A missing or unusable experimental artifact should not hide valid primary prices.
        pass
    return result, features

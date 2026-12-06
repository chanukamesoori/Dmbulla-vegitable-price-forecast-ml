"""Chronological, target-purged model comparison and artifact generation."""
import json
import platform
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from .data import ROOT, load_sources, checksums
from .features import BASE_FEATURES, WEATHER_FEATURES, build_panel

SEED = 42
VAL_START = pd.Timestamp("2024-01-01")
TEST_START = pd.Timestamp("2025-01-01")


def metrics(frame, prediction):
    actual = frame.target_price.to_numpy()
    pred = np.asarray(prediction)
    origin = frame.price_lkr_kg.to_numpy()
    return {
        "mae": round(float(mean_absolute_error(actual, pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(actual, pred))), 3),
        "wape_pct": round(float(100 * np.abs(actual-pred).sum()/np.abs(actual).sum()), 3) if np.abs(actual).sum() else None,
        "directional_accuracy_pct": round(float(100 * (np.sign(actual-origin) == np.sign(pred-origin)).mean()), 2),
        "n": len(frame),
    }


def make_model(name, features):
    numeric = [f for f in features if f != "vegetable"]
    pre = ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["vegetable"]),
        ("numbers", StandardScaler(), numeric),
    ], remainder="drop", sparse_threshold=0)
    if name == "linear": estimator = LinearRegression()
    elif name == "ridge": estimator = Ridge(alpha=100.0)
    elif name == "random_forest": estimator = RandomForestRegressor(n_estimators=70, min_samples_leaf=20, max_features=0.8, n_jobs=-1, random_state=SEED)
    elif name == "gradient_boosting": estimator = HistGradientBoostingRegressor(max_iter=150, max_leaf_nodes=15, l2_regularization=10, random_state=SEED)
    elif name in {"catboost", "catboost_d4", "catboost_d6"}:
        depth = {"catboost": 5, "catboost_d4": 4, "catboost_d6": 6}[name]
        estimator = CatBoostRegressor(iterations=300, depth=depth, learning_rate=0.04, l2_leaf_reg=10,
                                      loss_function="MAE", random_seed=SEED, verbose=False, thread_count=4, allow_writing_files=False)
    else: raise ValueError(name)
    return Pipeline([("preprocess", pre), ("regressor", estimator)])


def predict_prices(model, frame, features):
    # The supervised target is log(target/current). Its inverse keeps prices positive.
    ratio = model.predict(frame[features])
    try:
        with np.errstate(over="raise", invalid="raise"):
            prediction = frame.price_lkr_kg.to_numpy() * np.exp(ratio)
    except FloatingPointError as exc:
        raise ValueError("The price is outside the supported numeric range. Check the LKR/kg amount.") from exc
    if not np.isfinite(prediction).all() or (prediction <= 0).any():
        raise ValueError("Model produced an invalid price")
    return prediction


def slices(panel):
    train = panel[panel.target_date < VAL_START]
    val = panel[(panel.origin_date >= VAL_START) & (panel.target_date < TEST_START)]
    dev = panel[panel.target_date < TEST_START]
    test = panel[panel.origin_date >= TEST_START]
    return train, val, dev, test


def evaluate_groups(frame, predictions):
    out = {}
    for field in ["vegetable", "horizon"]:
        out[field] = {str(key): metrics(group, np.asarray(predictions)[group.index])
                      for key, group in frame.groupby(field)}
    bins = pd.qcut(frame.price_lkr_kg, q=4, duplicates="drop")
    out["price_quartile"] = {str(key): metrics(group, np.asarray(predictions)[group.index])
                             for key, group in frame.groupby(bins, observed=True)}
    volatile = (np.abs(frame.target_price/frame.price_lkr_kg - 1) >= 0.2)
    out["volatile_20pct"] = metrics(frame[volatile], np.asarray(predictions)[volatile.to_numpy()]) if volatile.any() else None
    return out


def main():
    for folder in ["data/processed", "models", "reports"]:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    prices, weather, mapping = load_sources()
    panel = build_panel(prices, weather, mapping)
    panel.to_csv(ROOT / "data/processed/supervised_panel.csv", index=False)
    train, val, dev, test = slices(panel)
    results = {"validation": {}, "test": {}, "groups": {}, "data": {}}
    results["data"] = {
        "price_rows": len(prices), "weather_rows": len(weather), "panel_rows": len(panel),
        "missing_targets_by_horizon": {str(h): int(len(prices) - (panel.horizon == h).sum()) for h in range(1,8)},
        "train_rows": len(train), "validation_rows": len(val), "test_rows": len(test),
        "train_origin_range": [str(train.origin_date.min().date()), str(train.origin_date.max().date())],
        "validation_origin_range": [str(val.origin_date.min().date()), str(val.origin_date.max().date())],
        "test_origin_range": [str(test.origin_date.min().date()), str(test.origin_date.max().date())],
        "checksums": checksums(), "seed": SEED,
        "versions": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "scikit_learn": sklearn.__version__},
    }
    valid_weather_train = train.dropna(subset=WEATHER_FEATURES)
    valid_weather_val = val.dropna(subset=WEATHER_FEATURES)
    candidates = [(name, BASE_FEATURES, train, val) for name in ["linear", "ridge", "random_forest", "gradient_boosting", "catboost", "catboost_d4", "catboost_d6"]]
    candidates += [("weather_catboost", BASE_FEATURES+WEATHER_FEATURES, valid_weather_train, valid_weather_val)]
    results["validation"]["persistence"] = metrics(val, val.price_lkr_kg)
    for name, features, tr, va in candidates:
        if len(tr) == 0 or len(va) == 0: continue
        model = make_model("catboost" if name == "weather_catboost" else name, features)
        y = np.log(tr.target_price/tr.price_lkr_kg)
        model.fit(tr[features], y)
        results["validation"][name] = metrics(va, predict_prices(model, va, features))
    # Select using validation only, with persistence as a safe fallback.
    operational = min(["persistence", "linear", "ridge", "random_forest", "gradient_boosting", "catboost", "catboost_d4", "catboost_d6"],
                      key=lambda x: results["validation"][x]["mae"])
    results["selected_operational"] = operational
    weather_selected = "weather_catboost" in results["validation"]
    results["weather_experiment_available"] = weather_selected
    results["test"]["persistence"] = metrics(test, test.price_lkr_kg)
    test = test.reset_index(drop=True)
    for name, features in [(operational, BASE_FEATURES), ("weather_catboost", BASE_FEATURES+WEATHER_FEATURES)]:
        if name == "persistence" or (name == "weather_catboost" and not weather_selected): continue
        tr = dev.dropna(subset=WEATHER_FEATURES) if name == "weather_catboost" else dev
        te = test.dropna(subset=WEATHER_FEATURES).reset_index(drop=True) if name == "weather_catboost" else test
        model = make_model("catboost" if name == "weather_catboost" else name, features)
        model.fit(tr[features], np.log(tr.target_price/tr.price_lkr_kg))
        prediction = predict_prices(model, te, features)
        results["test"][name] = metrics(te, prediction)
        results["groups"][name] = evaluate_groups(te, prediction)
        joblib.dump({"model": model, "features": features, "name": name}, ROOT / "models" / f"{name}.joblib")
        if name == operational:
            pd.DataFrame({"origin_date": te.origin_date, "target_date": te.target_date,
                          "vegetable": te.vegetable, "horizon": te.horizon,
                          "current_price": te.price_lkr_kg, "actual": te.target_price,
                          "predicted": prediction}).to_csv(ROOT / "reports/test_predictions.csv", index=False)
    if operational == "persistence":
        results["groups"]["persistence"] = evaluate_groups(test, test.price_lkr_kg)
    (ROOT / "reports/evaluation.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({"selected": operational, "validation": results["validation"], "test": results["test"]}, indent=2))


if __name__ == "__main__": main()

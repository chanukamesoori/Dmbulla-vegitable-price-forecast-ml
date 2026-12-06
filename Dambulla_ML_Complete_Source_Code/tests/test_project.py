import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from src.data import RAW, ROOT, VEGETABLES, load_sources
from src.features import BASE_FEATURES, WEATHER_FEATURES, build_panel, inference_features
from src.predict import load_artifact, predict
from src.validation import ForecastValidationError, validate_forecast


@pytest.fixture(scope="module")
def sources(): return load_sources()


@pytest.fixture
def valid_forecast(sources):
    _, weather, _ = sources
    return weather[(weather.date >= "2026-03-04") & (weather.date <= "2026-03-10")][
        ["date", "district", "temperature_mean_c", "temperature_max_c", "temperature_min_c", "precipitation_mm"]].copy()


def check(df, districts):
    return validate_forecast(df.to_csv(index=False).encode(), "2026-03-03", districts)


def test_source_schemas_and_coverage(sources):
    prices, weather, mapping = sources
    assert len(prices) == 15177 and len(weather) == 33498
    assert set(prices.vegetable) == set(VEGETABLES)
    assert len(weather.district.unique()) == 9
    assert mapping.groupby("vegetable").district.nunique().min() == 3


@pytest.mark.parametrize("file,change,message", [
    ("prices.csv", lambda d: pd.concat([d,d.iloc[[0]]]), "Duplicate"),
    ("prices.csv", lambda d: d.assign(price_lkr_kg=-1), "positive"),
    ("prices.csv", lambda d: d.assign(date="not-a-date"), "date"),
    ("historical_weather.csv", lambda d: pd.concat([d,d.iloc[[0]]]), "Duplicate"),
    ("historical_weather.csv", lambda d: d.assign(precipitation_mm=-1), "rainfall"),
    ("historical_weather.csv", lambda d: d.assign(temperature_min_c=90), "temperature"),
])
def test_source_rejects_corruption(tmp_path, monkeypatch, file, change, message):
    from src import data as module
    for name in ["prices.csv", "historical_weather.csv", "crop_district_mapping.csv"]:
        (tmp_path/name).write_bytes((RAW/name).read_bytes())
    path = tmp_path/file
    change(pd.read_csv(path)).to_csv(path,index=False)
    monkeypatch.setattr(module, "RAW", tmp_path)
    with pytest.raises(ValueError, match=message): module.load_sources()


@pytest.mark.parametrize("change, message", [
    (lambda d: d.drop(d.index[0]), "63"),
    (lambda d: d.assign(date="2026-03-05"), "dates"),
    (lambda d: d.assign(district="Badulla"), "District"),
    (lambda d: d.assign(temperature_mean_c=np.nan), "required"),
    (lambda d: d.assign(temperature_min_c=100), "minimum"),
    (lambda d: d.assign(precipitation_mm=-1), "mm"),
    (lambda d: d.assign(temperature_mean_c=300), "maximum"),
])
def test_invalid_forecasts(valid_forecast, sources, change, message):
    districts = sources[1].district.unique()
    with pytest.raises(ForecastValidationError, match=message): check(change(valid_forecast.copy()), districts)


def test_duplicate_and_units(valid_forecast, sources):
    districts = sources[1].district.unique()
    d = valid_forecast.copy(); d.loc[d.index[1], ["date", "district"]] = d.loc[d.index[0], ["date", "district"]]
    with pytest.raises(ForecastValidationError, match="duplicate"): check(d, districts)
    d = valid_forecast.copy(); d["temperature_mean_c"] = "wrong"
    with pytest.raises(ForecastValidationError, match="numeric"): check(d, districts)


def test_horizon_and_feature_consistency(sources, valid_forecast):
    prices, weather, mapping = sources
    panel = build_panel(prices, weather, mapping)
    assert ((panel.target_date - panel.origin_date).dt.days == panel.horizon).all()
    true_prices = prices.rename(columns={"date":"target_date", "price_lkr_kg":"observed"})
    checked = panel.merge(true_prices, on=["vegetable","target_date"], validate="many_to_one")
    assert (checked.target_price == checked.observed).all()
    origin = pd.Timestamp("2026-03-03")
    row = panel[(panel.vegetable=="Carrot") & (panel.origin_date==origin) & (panel.horizon==7)].iloc[0]
    inferred = inference_features("Carrot", row.price_lkr_kg, origin, valid_forecast, mapping).iloc[6]
    for key in BASE_FEATURES + WEATHER_FEATURES:
        if key == "vegetable": assert row[key] == inferred[key]
        else: assert np.isclose(row[key], inferred[key])


def test_all_crops_predict_and_download(sources, valid_forecast):
    prices, weather, mapping = sources
    forecast = check(valid_forecast, weather.district.unique())
    report = json.loads((ROOT/"reports/evaluation.json").read_text())
    for crop in VEGETABLES:
        result, _ = predict(crop, 200, "2026-03-03", forecast, mapping, report["selected_operational"])
        assert len(result) == 7 and result.date.iloc[-1] == pd.Timestamp("2026-03-10")
        assert np.isfinite(result.predicted_price_lkr_kg).all()
        assert (result.predicted_price_lkr_kg > 0).all()
        saved = pd.read_csv(io.BytesIO(result.to_csv(index=False).encode()))
        assert len(saved) == 7


def test_artifact_missing_or_corrupt(tmp_path, monkeypatch):
    from src import predict as module
    monkeypatch.setattr(module, "ROOT", tmp_path)
    (tmp_path/"models").mkdir()
    with pytest.raises(FileNotFoundError): load_artifact("missing")
    (tmp_path/"models/bad.joblib").write_text("not a model")
    with pytest.raises(RuntimeError): load_artifact("bad")

@pytest.mark.parametrize("payload", [b"", b"\xff", b"a"*100001, b'x,y,z\n1,2,3'])
def test_damaged_upload(payload,sources):
    with pytest.raises(ForecastValidationError):
        validate_forecast(payload,"2026-03-03",sources[1].district.unique())


def test_wrong_width_and_shifted_dates(sources,valid_forecast):
    original=valid_forecast.to_csv(index=False).splitlines()
    malformed="\n".join([original[0],*["1,"+line for line in original[1:]]])
    with pytest.raises(ForecastValidationError):
        validate_forecast(malformed.encode(),"2026-03-03",sources[1].district.unique())
    with pytest.raises(ValueError):
        predict("Carrot",200,"2026-03-02",valid_forecast,sources[2],"catboost_d4")


@pytest.mark.parametrize("price,origin",[(None,"2026-03-03"),(np.inf,"2026-03-03"),(0,"2026-03-03"),(200,"2099-01-01"),(200,"bad")])
def test_invalid_observation(price,origin,valid_forecast,sources):
    with pytest.raises(ValueError):
        predict("Carrot",price,origin,valid_forecast,sources[2],"catboost_d4")


def test_weather_sensitivity(sources,valid_forecast):
    control,_=predict("Carrot",250,"2026-03-03",valid_forecast,sources[2],"catboost_d4")
    perturbed=valid_forecast.copy()
    perturbed["precipitation_mm"] += 40
    scenario,_=predict("Carrot",250,"2026-03-03",perturbed,sources[2],"catboost_d4")
    np.testing.assert_array_equal(control.predicted_price_lkr_kg,scenario.predicted_price_lkr_kg)
    assert not np.allclose(control.realized_weather_scenario_lkr_kg,scenario.realized_weather_scenario_lkr_kg)


def test_failed_experiment_keeps_price_only(sources, valid_forecast):
    def loader(name):
        if name == "weather_catboost":
            raise RuntimeError("Corrupt experiment")
        return load_artifact(name)

    result, _ = predict("Carrot",250,"2026-03-03",valid_forecast,sources[2],"catboost_d4",loader)
    assert len(result)==7 and "realized_weather_scenario_lkr_kg" not in result


def test_features_at_inference_for_all_crops_and_leads(sources,valid_forecast):
    prices,weather,mapping=sources
    origin=pd.Timestamp("2026-03-03")
    covariates=build_panel(prices,weather,mapping)
    for crop in VEGETABLES:
        rows=covariates[(covariates.vegetable==crop)&(covariates.origin_date==origin)]
        features=inference_features(crop,rows.price_lkr_kg.iloc[0],origin,valid_forecast,mapping)
        cols=BASE_FEATURES+WEATHER_FEATURES
        pd.testing.assert_frame_equal(features.set_index("horizon",drop=False).loc[rows.horizon,cols].reset_index(drop=True),
                                      rows[cols].reset_index(drop=True),check_dtype=False)

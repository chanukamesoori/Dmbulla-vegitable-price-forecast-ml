"""Read-only reconstruction and paired analysis of the frozen historical test."""
import json
import numpy as np
import pandas as pd
from .data import ROOT, checksums, load_sources
from .features import BASE_FEATURES, WEATHER_FEATURES
from .predict import load_artifact
from .train import metrics


def main():
    prices, weather, mapping = load_sources()
    report = json.loads((ROOT / "reports/evaluation.json").read_text())
    assert checksums() == report["data"]["checksums"]
    panel = pd.read_csv(ROOT / "data/processed/supervised_panel.csv", parse_dates=["origin_date","target_date"])
    observed = prices.set_index(["vegetable","date"]).price_lkr_kg
    # Enumerate the complete Cartesian product, then retain only recorded target dates.
    rows = prices.rename(columns={"date":"origin_date"}).merge(pd.DataFrame({"horizon":range(1,8)}), how="cross")
    rows["target_date"] = rows.origin_date + pd.to_timedelta(rows.horizon, unit="D")
    rows["target_price"] = observed.reindex(pd.MultiIndex.from_frame(rows[["vegetable","target_date"]])).to_numpy()
    rows = rows.dropna().sort_values(["origin_date","vegetable","horizon"]).reset_index(drop=True)
    rows["year"] = rows.target_date.dt.year
    rows["origin_dow"] = rows.origin_date.dt.day_of_week
    rows["target_dow"] = rows.target_date.dt.day_of_week
    angle = 2*np.pi*rows.target_date.dt.day_of_year/365.25
    rows["month_sin"], rows["month_cos"] = np.sin(angle), np.cos(angle)
    daily = weather.merge(mapping,on="district").groupby(["vegetable","date"])[["precipitation_mm","temperature_mean_c"]].mean()
    rows["rain_cumulative_mm"] = 0.
    rows["temperature_mean_c"] = 0.
    rows["rain_target_mm"] = 0.
    for lead in range(1,8):
        keep = rows.horizon >= lead
        key = pd.MultiIndex.from_arrays([rows.loc[keep,"vegetable"], rows.loc[keep,"origin_date"]+pd.Timedelta(days=lead)])
        values = daily.loc[key]
        rows.loc[keep,"rain_cumulative_mm"] += values.precipitation_mm.to_numpy()
        rows.loc[keep,"temperature_mean_c"] += values.temperature_mean_c.to_numpy()/rows.loc[keep,"horizon"]
        end = rows.horizon == lead
        rows.loc[end,"rain_target_mm"] = values.precipitation_mm.to_numpy()[end[keep]]
    pd.testing.assert_frame_equal(rows[panel.columns],panel,check_dtype=False,rtol=1e-10,atol=1e-10)
    assert not rows.duplicated(["vegetable","origin_date","horizon"]).any()
    test = rows[rows.origin_date >= "2025-01-01"].copy()
    dev = rows[rows.target_date < "2025-01-01"]
    train = rows[rows.target_date < "2024-01-01"]
    val = rows[(rows.origin_date >= "2024-01-01") & (rows.target_date < "2025-01-01")]
    assert train.target_date.max() < val.origin_date.min() and dev.target_date.max() < test.origin_date.min()
    test["persistence"] = test.price_lkr_kg
    importance = {}
    fit = {}
    for name, fields in [("catboost_d4",BASE_FEATURES),("weather_catboost",BASE_FEATURES+WEATHER_FEATURES)]:
        model = load_artifact(name)["model"]
        test[name] = np.exp(model.predict(test[fields]))*test.price_lkr_kg
        fit[name] = metrics(dev,np.exp(model.predict(dev[fields]))*dev.price_lkr_kg)
        importance[name] = dict(zip(model[0].get_feature_names_out(),model[-1].get_feature_importance()))
    for name in report["test"]:
        assert metrics(test,test[name]) == report["test"][name]
    logged = pd.read_csv(ROOT/"reports/test_predictions.csv",parse_dates=["origin_date","target_date"])
    pd.testing.assert_frame_equal(test[["origin_date","target_date","vegetable","horizon","price_lkr_kg","target_price","catboost_d4"]].set_axis(logged.columns,axis=1).reset_index(drop=True),logged,check_dtype=False)
    test["quarter"] = test.target_date.dt.quarter
    test["price_band"] = pd.qcut(test.price_lkr_kg,4)
    test["large_move"] = (test.target_price/test.price_lkr_kg-1).abs() >= .2
    def summary(group):
        error = group.catboost_d4-group.target_price
        return [len(group),*[round((group[k]-group.target_price).abs().mean(),3) for k in report["test"]],round(error.mean(),3),round(error.abs().quantile(.9),3)]
    tables = {key:{str(k):summary(g) for k,g in test.groupby(key,observed=True)} for key in ["vegetable","horizon","quarter","price_band","large_move"]}
    # Resample contiguous blocks of 14 calendar days, retaining all crops/horizons together.
    gain = (test.target_price-test.persistence).abs()-(test.target_price-test.catboost_d4).abs()
    days = gain.groupby(test.origin_date).agg(["sum","count"]).asfreq("D",fill_value=0).to_numpy()
    rng = np.random.default_rng(42)
    indices = (rng.integers(len(days),size=(2000,int(np.ceil(len(days)/14)),1))+np.arange(14))%len(days)
    sums = days[indices.reshape(2000,-1)[:,:len(days)]].sum(axis=1)
    out = dict(panel_rows=len(rows),test_rows=len(test),unique_test_targets=len(test.drop_duplicates(["vegetable","target_date"])),unique_origin_dates=test.origin_date.nunique(),test=report["test"],development_fit=fit,group_columns=["rows",*report["test"],"signed_price_only_bias","p90_price_only_absolute_error"],groups=tables,importance=importance,mean_gain_interval=np.quantile(sums[:,0]/sums[:,1],[.025,.975]).tolist(),distributions={label:{k:part[k].quantile([.1,.5,.9]).tolist() for k in ["price_lkr_kg",*WEATHER_FEATURES]} for label,part in [("train",train),("test",test)]},price_range=prices.price_lkr_kg.agg(["min","max"]).tolist())
    (ROOT/"reports/audit_evidence.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__ == "__main__":
    main()

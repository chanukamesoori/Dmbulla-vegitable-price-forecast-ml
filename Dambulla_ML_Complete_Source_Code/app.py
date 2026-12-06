"""Dambulla Vegetable Price Intelligence — Streamlit interface."""
import json
import hashlib
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.data import ROOT, VEGETABLES
from src.predict import predict
from src.validation import validate_forecast

st.set_page_config(page_title="Dambulla Vegetable Price Intelligence", page_icon="🥬", layout="wide")
st.markdown("""<style>
html, body, [class*="css"], [data-testid="stApp"] {font-family:'DM Sans',sans-serif;}
[data-testid="stApp"] {background:#f6f8f3;color:#17332a;}
.block-container {max-width:1180px;padding-top:1.5rem;padding-bottom:3rem;}
h1,h2,h3 {font-family:'Manrope',sans-serif;color:#173d2b;letter-spacing:-.035em;}
h1 {font-weight:800!important;font-size:2.45rem!important;line-height:1.12!important;}
h2 {font-size:1.45rem!important;}
.hero {background:linear-gradient(115deg,#123b29,#236b42);border-radius:24px;padding:28px 34px;color:white;margin-bottom:24px;box-shadow:0 12px 32px #1639271c;}
.hero h1 {color:white!important;margin:0 0 5px;font-size:2.35rem!important;}
.hero p {color:#d6ebdb;margin:0;font-size:1.03rem;}
.eyebrow {font-size:.75rem;font-weight:800;letter-spacing:.12em;text-transform:uppercase;color:#b7d6bb;margin-bottom:9px;}
.section-kicker {font-size:.79rem;font-weight:800;letter-spacing:.1em;text-transform:uppercase;color:#4d7f5e;margin-bottom:4px;}
.glass {background:white;border:1px solid #e2e9df;border-radius:20px;padding:23px 24px;margin:12px 0 20px;box-shadow:0 8px 25px #1b41210a;}
.metric-card {background:white;border:1px solid #e0e9dd;border-radius:18px;padding:19px 21px;min-height:115px;box-shadow:0 8px 24px #1b41210a;}
.metric-label {font-size:.81rem;color:#617367;font-weight:700;}
.metric-value {font-family:Manrope,sans-serif;color:#173d2b;font-size:1.35rem;font-weight:800;margin-top:9px;}
.fineprint {font-size:.86rem;color:#52695a;line-height:1.5;}
div.stButton > button[kind="primary"] {background:#236b42;border-color:#236b42;border-radius:12px;font-weight:700;min-height:48px;}
div.stDownloadButton > button {border-color:#adccb5;color:#20593a;border-radius:11px;font-weight:700;}
[data-testid="stFileUploader"] {background:#f9fcf8;border:1px dashed #b6cdb8;border-radius:14px;padding:6px;}
@media(max-width:700px){.block-container{padding:1rem}.hero{padding:22px}.hero h1{font-size:1.8rem!important}.metric-card{min-height:95px}}
</style>""", unsafe_allow_html=True)


@st.cache_data
def data_and_report():
    mapping = pd.read_csv(ROOT / "data/raw/crop_district_mapping.csv")
    prices = pd.read_csv(ROOT / "data/raw/prices.csv", parse_dates=["date"])
    report = json.loads((ROOT / "reports/evaluation.json").read_text())
    return mapping, prices, report


def blank_template(origin, districts):
    dates = pd.date_range(pd.Timestamp(origin) + pd.Timedelta(days=1), periods=7)
    return pd.DataFrame([{"date": d.date().isoformat(), "district": district,
                          "temperature_mean_c": "", "temperature_max_c": "",
                          "temperature_min_c": "", "precipitation_mm": ""}
                         for d in dates for district in districts]).to_csv(index=False).encode()


def price_fmt(value): return f"LKR {value:,.2f}/kg"


def card(label, value):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)


try:
    mapping, prices, report = data_and_report()
except Exception as exc:
    st.error(f"Project data or evaluation report is unavailable: {exc}. Run `python -m src.train`.")
    st.stop()

st.markdown('<div class="hero"><div class="eyebrow">Dambulla Dedicated Economic Centre · Sri Lanka</div><h1>Dambulla Vegetable Price Intelligence</h1><p>Seven-Day Wholesale Price Forecasting</p></div>', unsafe_allow_html=True)
page = st.segmented_control("Explore", ["Predict", "Historical insights", "About the model"], default="Predict", label_visibility="collapsed")

if page == "Predict":
    st.header("Build a seven-day outlook")
    st.caption("The main outlook uses the observed price, vegetable and calendar. Your weather upload powers a separate experimental estimate trained on later-observed weather. Its accuracy with issued forecasts remains untested.")
    left, right = st.columns([1.07, .93], gap="large")
    with left:
        vegetable = st.selectbox("Vegetable", VEGETABLES, index=3, help="Select the crop represented by your observed Dambulla wholesale price.")
        current_price = st.number_input("Current observed wholesale price (LKR/kg)", min_value=0.01, value=None, placeholder="Enter the observed LKR/kg", step=10.0, format="%.2f")
        observation_date = st.date_input("Price observation date", value=datetime.now(ZoneInfo("Asia/Colombo")).date(), max_value=datetime.now(ZoneInfo("Asia/Colombo")).date(), help="Use the date when this price was actually recorded.")
        upload = st.file_uploader("Seven-day weather forecast CSV", type=["csv"], max_upload_size=1, help="Exactly nine districts for each of seven dates immediately after the observation date.")
        submit = st.button("Predict 7 days", type="primary", use_container_width=True)
    with right:
        st.markdown('<div class="glass"><div class="section-kicker">Upload guide</div><h3>Prepare your weather file</h3><p class="fineprint">Use a CSV under 100 KB with 63 rows: nine districts × seven consecutive dates. Enter mean, maximum and minimum temperature in °C and precipitation in mm. Keep one row for each district and date. The template is blank by design; fill it with a genuine forecast.</p></div>', unsafe_allow_html=True)
        districts = sorted(mapping.district.unique())
        st.download_button("Download blank CSV template", blank_template(observation_date, districts),
                           file_name=f"dambulla_weather_template_{observation_date}.csv", mime="text/csv", use_container_width=True)
        st.caption("Mapped cultivation areas are national proxies, not verified Dambulla supply routes. Districts have equal weight.")
    signature = (vegetable, current_price, observation_date,
                 hashlib.sha256(upload.getvalue()).hexdigest() if upload is not None else None)
    if "forecast_result" in st.session_state and st.session_state.forecast_result[-1] != signature:
        st.session_state.pop("forecast_result", None)
    if submit:
        if current_price is None:
            st.error("Enter the observed wholesale price in LKR/kg.")
        elif upload is None:
            st.error("Upload a completed weather forecast CSV. Download the blank template above if you need the required format.")
        else:
            try:
                forecast = validate_forecast(upload.getvalue(), observation_date, districts)
                with st.spinner("Preparing seven-day outlook…"):
                    result, feature_rows = predict(vegetable, current_price, observation_date, forecast, mapping,
                                                   report["selected_operational"])
                st.session_state["forecast_result"] = (result, forecast, vegetable, current_price, observation_date, signature)
            except (ValueError, FileNotFoundError, RuntimeError, ArithmeticError) as exc:
                st.error(str(exc))
                st.session_state.pop("forecast_result", None)
    if "forecast_result" in st.session_state:
        result, forecast, vegetable, current_price, observation_date, _ = st.session_state.forecast_result
        age = (datetime.now(ZoneInfo("Asia/Colombo")).date() - observation_date).days
        if age > 0:
            st.warning(f"The observed price dates from {observation_date}. This is a scenario starting on {observation_date}, not a current market forecast.")
        if "realized_weather_scenario_lkr_kg" not in result:
            st.info("The experimental weather model is unavailable. The price-only outlook is available below.")
        st.header(f"{vegetable} · {result.date.iloc[0].date()} to {result.date.iloc[-1].date()}")
        day7 = result.predicted_price_lkr_kg.iloc[-1]
        change = (day7/current_price-1)*100
        cols = st.columns(4)
        with cols[0]: card("Current observed price", price_fmt(current_price))
        with cols[1]: card("Predicted day-7 price", price_fmt(day7))
        with cols[2]: card("Predicted seven-day change", f"{change:+.1f}%")
        with cols[3]: card("Expected direction", "Higher" if change > 0 else "Lower" if change < 0 else "Flat")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[pd.Timestamp(observation_date)], y=[current_price], mode="markers",
                                 name="Observed price", marker=dict(color="#d7923d", size=13, symbol="diamond")))
        fig.add_trace(go.Scatter(x=result.date, y=result.predicted_price_lkr_kg, mode="lines+markers",
                                 name="Price-only forecast", line=dict(color="#217447", width=3), marker=dict(size=8),
                                 hovertemplate="%{x|%d %b %Y}<br>LKR %{y:,.2f}/kg<extra></extra>"))
        fig.update_layout(template="plotly_white", height=400, margin=dict(l=20,r=20,t=30,b=20),
                          xaxis_title="Forecast date", yaxis_title="Wholesale price (LKR/kg)",
                          legend=dict(orientation="h", y=1.12), hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("The amber diamond is the price you entered. Green markers are predictions; prices for days without market observations remain model estimates.")
        display = result[["date", "day", "predicted_price_lkr_kg", "daily_change_pct", "change_vs_current_pct"]].copy()
        display.date = display.date.dt.strftime("%Y-%m-%d")
        st.dataframe(display.round(2).rename(columns={"date":"Date", "day":"Day", "predicted_price_lkr_kg":"Predicted LKR/kg",
                                             "daily_change_pct":"Daily change %", "change_vs_current_pct":"Change vs observed %"}),
                     hide_index=True, use_container_width=True)
        st.download_button("Download seven-day predictions", result.to_csv(index=False).encode(),
                           file_name=f"{vegetable.lower().replace(' ','_')}_forecast_{observation_date}.csv",
                           mime="text/csv")
        st.header("Uploaded forecast summary")
        relevant = forecast[forecast.district.isin(mapping[mapping.vegetable == vegetable].district)]
        c1,c2,c3 = st.columns(3)
        c1.metric("Mapped districts", len(relevant.district.unique()))
        c2.metric("Mean district rainfall · 7 days", f"{relevant.groupby('district').precipitation_mm.sum().mean():.1f} mm")
        c3.metric("Mean forecast temperature", f"{relevant.temperature_mean_c.mean():.1f} °C")
        daily_rain = relevant.groupby("date").precipitation_mm.mean()
        rain_chart = go.Figure(go.Bar(x=daily_rain.index, y=daily_rain.values, marker_color="#417da0"))
        rain_chart.update_layout(title="Forecast rainfall across mapped districts", yaxis_title="Mean daily rainfall (mm)",
                                 height=280, margin=dict(l=15,r=15,t=45,b=25))
        st.plotly_chart(rain_chart, use_container_width=True)
        district_summary = relevant.groupby("district",as_index=False).agg(forecast_rainfall_7d_mm=("precipitation_mm","sum"), forecast_mean_temperature_c=("temperature_mean_c","mean"))
        st.dataframe(district_summary, hide_index=True, use_container_width=True)
        if "realized_weather_scenario_lkr_kg" in result:
            with st.expander("Experimental weather-scenario estimate"):
                st.warning("This model was trained and backtested with weather observed after each historical prediction date. Uploaded forecasts have errors; this experiment has not been prospectively validated with archived issue-time forecasts. Treat its output as a scenario, not a verified live forecast.")
                st.dataframe(result[["date","predicted_price_lkr_kg","realized_weather_scenario_lkr_kg"]].rename(columns={
                    "date":"Date", "predicted_price_lkr_kg":"Price-only (LKR/kg)",
                    "realized_weather_scenario_lkr_kg":"Experimental scenario (LKR/kg)"
                }), hide_index=True, use_container_width=True)
        st.info("Historical test MAE for the primary price-only model: " +
                f"{report['test'][report['selected_operational']]['mae']:.2f} LKR/kg across observed target dates. " +
                "This is a historical backtest, not measured future performance. The model does not establish that weather causes price changes.")

elif page == "Historical insights":
    st.header("Explore observed wholesale prices")
    st.caption("These are historical Dambulla observations from the supplied dataset, not current market quotes.")
    crop = st.selectbox("Vegetable", VEGETABLES, index=3)
    subset = prices[prices.vegetable == crop].sort_values("date")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Observations", f"{len(subset):,}")
    c2.metric("Historical minimum", price_fmt(subset.price_lkr_kg.min()))
    c3.metric("Historical maximum", price_fmt(subset.price_lkr_kg.max()))
    c4.metric("Observed days", f"{len(subset)/((subset.date.max()-subset.date.min()).days+1):.0%}")
    fig = go.Figure(go.Scatter(x=subset.date,y=subset.price_lkr_kg,mode="lines",line=dict(color="#217447",width=1.5),name=crop))
    fig.update_layout(template="plotly_white",height=430,xaxis_title="Observation date",yaxis_title="LKR/kg",margin=dict(l=20,r=20,t=20,b=20))
    st.plotly_chart(fig,use_container_width=True)
    st.caption(f"Available from {subset.date.min().date()} through {subset.date.max().date()}. Median absolute change between consecutive observed prices: {subset.price_lkr_kg.diff().abs().median():.2f} LKR/kg. Those observations can be several calendar days apart.")

else:
    st.header("How to read this forecast")
    st.write("The primary model is a direct, pooled seven-day regression with forecast horizon as a feature. It uses the selected vegetable, one observed price, its date and calendar features. No earlier price history is required from the user. The model was selected by 2024 validation MAE, then evaluated on 2025–2026 observations after excluding labels that crossed each split boundary.")
    st.write(f"Selected operational model: **{report['selected_operational'].replace('_',' ').title()}**. It predicts a log price ratio, which is converted to LKR/kg. A persistence forecast and linear, ridge, random forest, gradient boosting and CatBoost regressors were compared.")
    comparison = pd.DataFrame([{"Model":name.replace('_',' ').title(), "Validation MAE":m["mae"], "Validation RMSE":m["rmse"], "Validation WAPE %":m["wape_pct"]} for name,m in report["validation"].items()])
    st.dataframe(comparison,hide_index=True,use_container_width=True)
    st.write("**Historical test results**")
    st.dataframe(pd.DataFrame([{"Model":name.replace('_',' ').title(), **m} for name,m in report["test"].items()]),hide_index=True,use_container_width=True)
    st.warning("The weather experiment uses realized future weather in historical backtests. Those scores are oracle-weather scenario results, not prospective forecast performance. No issue-time forecast archive was integrated. Uploaded forecast errors may reduce performance.")
    st.write("Mapped districts are approximate national cultivation areas, equally weighted because verified Dambulla supply shares were unavailable. Missing market-price dates are excluded from target evaluation. There are no calibrated prediction intervals, causal claims or claims of live forecast accuracy.")
    st.caption("Sources: supplied Dambulla wholesale price dataset, historical district weather dataset and provisional crop-district mapping. See the data card and technical report for provenance and audit details.")

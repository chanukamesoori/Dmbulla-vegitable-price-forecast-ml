"""Streamlit workspace for Dambulla wholesale price forecasts."""
import hashlib
import json
from datetime import datetime
from html import escape
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data import ROOT, VEGETABLES
from src.predict import predict
from src.validation import validate_forecast

st.set_page_config(page_title="Dambulla Vegetable Price Intelligence", page_icon="🌱", layout="wide")
st.html(ROOT / "dashboard.css")

PRIMARY = "predicted_price_lkr_kg"
SCENARIO = "realized_weather_scenario_lkr_kg"
GREEN = "#176544"
BLUE = "#265e93"
INK = "#233f32"
PRICE_HOVER = "%{x|%d %b %Y}<br>LKR %{y:,.2f}/kg<extra>%{fullData.name}</extra>"


@st.cache_data
def data_and_report():
    mapping = pd.read_csv(ROOT / "data/raw/crop_district_mapping.csv")
    prices = pd.read_csv(ROOT / "data/raw/prices.csv", parse_dates=["date"])
    report = json.loads((ROOT / "reports/evaluation.json").read_text())
    return mapping, prices, report


def blank_template(origin, districts):
    dates = pd.date_range(pd.Timestamp(origin) + pd.Timedelta(days=1), periods=7)
    return pd.DataFrame([
        {"date": date.date().isoformat(), "district": district, "temperature_mean_c": "",
         "temperature_max_c": "", "temperature_min_c": "", "precipitation_mm": ""}
        for date in dates for district in districts
    ]).to_csv(index=False).encode()


def price_fmt(value):
    return f"LKR {value:,.2f}/kg"


def metrics(items, featured=None):
    cards = []
    for label, value in items:
        style = ' class="featured"' if label == featured else ""
        cards.append(f"<div{style}><dt>{escape(label)}</dt><dd>{escape(str(value))}</dd></div>")
    st.html('<dl class="metric-grid">' + "".join(cards) + "</dl>")


def table(frame, label):
    # Native HTML keeps these short tables readable by assistive technology.
    headers = "".join(f'<th scope="col">{escape(str(col))}</th>' for col in frame.columns)
    rows = []
    for row in frame.itertuples(index=False, name=None):
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in row)
        rows.append(f"<tr>{cells}</tr>")
    name = escape(label, quote=True)
    st.html(f'<div class="table-scroll" role="region" aria-label="{name}" tabindex="0">'
            f'<table aria-label="{name}"><thead><tr>{headers}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def chart(fig, y_title, alt, *, seven_days=False, height=320):
    fig.update_layout(
        template="plotly_white", paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(family="Arial, sans-serif", size=13, color=INK),
        height=height, margin=dict(l=4, r=12, t=10, b=8),
        hoverlabel=dict(bgcolor="white", font_color=INK),
        legend=dict(orientation="h", yanchor="top", y=-.18, x=0, font_size=12),
        dragmode=False,
    )
    fig.update_yaxes(title_text=y_title, automargin=True, gridcolor="#dce6dd", zerolinecolor="#b4c6b6")
    fig.update_xaxes(showgrid=False, automargin=True, nticks=5, fixedrange=seven_days,
                     tickformat="%d %b" if seven_days else None)
    st.plotly_chart(fig, theme=None, width="stretch", alt=alt,
                    config={"displayModeBar": False, "scrollZoom": False, "responsive": True})


def forecast_chart(result, origin, price):
    labels = {"Observed": "◆ Observed", "Price-only": "● Price-only", "Weather scenario": "□ Weather scenario"}
    options = list(labels) if SCENARIO in result else ["Observed", "Price-only"]
    visible = st.pills("Visible series", options, default=options, selection_mode="multi",
                       format_func=labels.get, key=f"series_{len(options)}", wrap=True)
    fig = go.Figure()
    fig.update_layout(showlegend=False)
    fig.add_scatter(x=[pd.Timestamp(origin)], y=[price], name="Observed",
                    mode="markers", marker=dict(color="#945319", size=13, symbol="diamond"),
                    hovertemplate=PRICE_HOVER, visible="Observed" in visible, zorder=5)
    for column, name, color, dash, symbol in [
        (PRIMARY, "Price-only", GREEN, "solid", "circle"),
        (SCENARIO, "Weather scenario", BLUE, "dash", "square-open"),
    ]:
        if column not in result:
            continue
        # The connector has no forecast markers or hover values.
        fig.add_scatter(x=[pd.Timestamp(origin), result.date.iloc[0]], y=[price, result[column].iloc[0]],
                        mode="lines", line=dict(color=color, width=1.5, dash="dot"),
                        legendgroup=column, visible=name in visible, hoverinfo="skip")
        fig.add_scatter(x=result.date, y=result[column].tolist(), name=name, mode="lines+markers",
                        legendgroup=column, visible=name in visible, line=dict(color=color, width=3, dash=dash),
                        marker=dict(size=8, symbol=symbol), hovertemplate=PRICE_HOVER)
    if not visible:
        st.info("Select a series above to display the price chart.")
        return
    chart(fig, "Price (LKR/kg)", "Observed price and seven daily estimates. Exact values follow in the forecast table.",
          seven_days=True, height=335)


def show_results(result, forecast, crop, price, origin, mapping, report):
    with st.container(key="result-summary"):
        st.header(f"{crop} price forecast")
        start, end = result.date.iloc[[0, -1]]
        st.caption(f"{start:%d %b %Y} – {end:%d %b %Y} · Primary model summary")
        if origin < datetime.now(ZoneInfo("Asia/Colombo")).date():
            st.info(f"Historical scenario using the price observed on {origin:%d %b %Y}.")
        day7 = result[PRIMARY].iloc[-1]
        change = result.change_vs_current_pct.iloc[-1]
        direction = "↑ Increase" if change > 0 else "↓ Decrease" if change < 0 else "→ Stable"
        metrics([("Current observed price", price_fmt(price)), ("Predicted day-7 price", price_fmt(day7)),
                 ("Expected seven-day price change", f"{change:+.2f}%"), ("Expected price direction", direction)],
                featured="Predicted day-7 price")

        with st.container(key="outlook"):
            st.subheader("Seven-Day Wholesale Price Outlook")
            forecast_chart(result, origin, price)
            st.markdown("**Primary Forecast — Price-Only CatBoost** uses the observed price, vegetable and calendar.")
            if SCENARIO in result:
                st.markdown("**Experimental Forecast — Weather Scenario** also uses your uploaded forecast. "
                            "Historical evaluation used weather observed later. Accuracy with issued forecasts is unverified.")
            else:
                st.info("The experimental weather estimate is unavailable for this run.")
            st.caption("The diamond marks your observation. Dotted segments connect it to day one. "
                       "The circles mark price-only estimates. Open squares mark the weather scenario.")
    with st.container(key="daily-table"):
        st.subheader("Daily forecast values")
        display = pd.DataFrame({
            "Forecast date": result.date.dt.strftime("%Y-%m-%d"), "Day": result.day,
            "Primary price (LKR/kg)": result[PRIMARY].map("{:.2f}".format),
        })
        if SCENARIO in result:
            display["Experimental estimate (LKR/kg)"] = result[SCENARIO].map("{:.2f}".format)
        display["Daily change (%)"] = result.daily_change_pct.map("{:+.2f}".format)
        display["Change from current (%)"] = result.change_vs_current_pct.map("{:+.2f}".format)
        table(display, "Daily forecast values")
        st.caption("Both changes use the primary price. Day one is compared with the observed price.")
        filename = f"{crop.lower().replace(' ', '_')}_forecast_{origin}"
        with st.container(horizontal=True):
            st.download_button("Download forecast CSV", display.to_csv(index=False), filename + "_display.csv",
                               "text/csv", on_click="ignore", icon=":material/download:")
            st.download_button("Full-precision CSV", result.to_csv(index=False), filename + ".csv",
                               "text/csv", on_click="ignore")
    show_weather(forecast, crop, mapping)
    error = report["test"][report["selected_operational"]]["mae"]
    st.caption(f"Historical mean absolute error for the primary model was {error:.3f} LKR/kg. "
               "Individual forecast errors can be larger.")


def show_weather(forecast, crop, mapping):
    districts = sorted(mapping.loc[mapping.vegetable == crop, "district"].unique())
    relevant = forecast[forecast.district.isin(districts)]
    summary = relevant.groupby("district").agg(rain=("precipitation_mm", "sum"), temp=("temperature_mean_c", "mean"))
    daily_rain = relevant.groupby("date").precipitation_mm.mean()
    with st.container(key="weather"):
        st.header("Weather Outlook for Cultivation Districts")
        st.write(f"**{crop}** · " + ", ".join(districts))
        metrics([("Mapped districts", len(summary)),
                 ("Seven-day rainfall per district (mean)", f"{summary.rain.mean():.1f} mm"),
                 ("Mean forecast temperature", f"{relevant.temperature_mean_c.mean():.1f} °C")])
        st.subheader("Daily rainfall")
        fig = go.Figure(go.Bar(x=daily_rain.index, y=daily_rain.tolist(), marker_color=BLUE,
                               hovertemplate="%{x|%d %b %Y}<br>District mean: %{y:.2f} mm<extra></extra>"))
        fig.update_yaxes(rangemode="tozero")
        chart(fig, "Mean rainfall (mm)", "Daily mean precipitation across the mapped districts, equally weighted.",
              seven_days=True, height=235)
        st.subheader("District comparison")
        table(pd.DataFrame({"District": summary.index, "Seven-day precipitation (mm)": summary.rain.map("{:.2f}".format),
                            "Mean forecast temperature (°C)": summary.temp.map("{:.2f}".format)}),
              "District comparison")
        st.caption("Cultivation districts are approximate national production areas, not verified suppliers to Dambulla.")


def forecast_page(mapping, report):
    districts = sorted(mapping.district.unique())
    today = datetime.now(ZoneInfo("Asia/Colombo")).date()
    # A fresh result starts with the entry panel closed. Opening it is local to the browser.
    revision = st.session_state.get("forecast_revision", 0)
    with st.expander("Forecast inputs", expanded=revision == 0, key=f"input_panel_{revision}"), st.container(key="entry"):
        left, right = st.columns(2, gap="medium")
        with left:
            st.subheader("Market observation")
            crop = st.selectbox("Vegetable", VEGETABLES, index=3, key="forecast_crop")
            price = st.number_input("Current observed price (LKR/kg)", min_value=.01, value=None,
                                    placeholder="Enter the wholesale price", step=10., format="%.2f")
            origin = st.date_input("Price observation date", value=today, max_value=today,
                                   help="Choose the day the price was recorded at Dambulla.")
        with right, st.container(key="weather-file"):
            st.subheader("Weather forecast file")
            st.write("Fill the template for all nine districts on each of the next seven dates (63 rows). "
                     "Enter mean, maximum and minimum temperature in °C and rainfall in mm.")
            st.download_button("Download CSV template", blank_template(origin, districts),
                               f"dambulla_weather_template_{origin}.csv", "text/csv", on_click="ignore",
                               icon=":material/download:")
            upload = st.file_uploader("Seven-day weather forecast CSV", type=["csv"], max_upload_size=1, key="weather_upload",
                                      help="Use a completed UTF-8 CSV up to 100,000 bytes.")
            first = origin + pd.Timedelta(days=1)
            last = origin + pd.Timedelta(days=7)
            st.caption(f"Required dates · {first:%d %b} – {last:%d %b %Y} · Up to 100 KB")
        submit = st.button(f"Predict 7 days for {crop}", type="primary", icon=":material/trending_up:")
        st.caption("Your observation drives the primary forecast. The weather file supplies the experimental estimate.")

    payload = upload.getvalue() if upload is not None else None
    signature = (crop, price, origin, hashlib.sha256(payload).digest() if payload is not None else None)
    previous = st.session_state.get("forecast_result")
    if previous is not None and previous[0] != signature:
        st.session_state.pop("forecast_result")
    if submit:
        if price is None:
            st.error("Enter the observed wholesale price in LKR/kg.")
        elif payload is None:
            st.error("Upload a completed weather forecast CSV. Use the dated template above to prepare it.")
        else:
            try:
                with st.spinner("Calculating seven daily prices…"):
                    forecast = validate_forecast(payload, origin, districts)
                    result, _ = predict(crop, price, origin, forecast, mapping, report["selected_operational"])
                st.session_state.forecast_result = signature, result, forecast
                st.session_state.forecast_revision = revision + 1
                st.rerun()
            except (ValueError, FileNotFoundError, RuntimeError, ArithmeticError) as exc:
                st.session_state.pop("forecast_result", None)
                st.error(str(exc))
    if "forecast_result" in st.session_state:
        _, result, forecast = st.session_state.forecast_result
        show_results(result, forecast, crop, price, origin, mapping, report)


def history_page(prices):
    with st.container(key="history"):
        st.header("Historical wholesale prices")
        st.write("Explore recorded Dambulla wholesale prices. Historical observations end in March 2026.")
        left, right = st.columns([1, 2])
        crop = left.selectbox("Vegetable", VEGETABLES, index=3, key="history_crop")
        data = prices[prices.vegetable == crop].sort_values("date")
        first, last = data.date.min().date(), data.date.max().date()
        period = right.selectbox("Date range", ["Last 90 days", "Last year", "All observations", "Custom dates"],
                                 index=2, key="history_period")
        start, end = first, last
        if period == "Custom dates":
            bounds = st.date_input("Observation range", value=(first, last), min_value=first, max_value=last,
                                   key=f"range_{crop}")
            if len(bounds) != 2:
                st.info("Select both a start date and an end date.")
                return
            start, end = bounds
        elif period != "All observations":
            days = 90 if period == "Last 90 days" else 365
            start = max(first, last - pd.Timedelta(days=days - 1))
        subset = data[data.date.between(pd.Timestamp(start), pd.Timestamp(end))]
        st.caption(f"Selected window · {start:%d %b %Y} – {end:%d %b %Y}")
        if subset.empty:
            st.info("There are no recorded prices for this crop in the selected window.")
            return
        values = subset.price_lkr_kg
        metrics([("Observations", f"{len(subset):,}"), ("Historical minimum", price_fmt(values.min())),
                 ("Historical maximum", price_fmt(values.max())), ("Observed days", f"{len(subset)/((end-start).days+1):.0%}")])
        st.subheader(f"{crop} price history")
        fig = go.Figure(go.Scatter(x=subset.date, y=values.tolist(), mode="markers", name=crop,
                                     marker=dict(size=5, color=GREEN), hovertemplate=PRICE_HOVER))
        chart(fig, "Price (LKR/kg)", f"{len(subset):,} recorded {crop} prices within the selected window.")
        st.write(f"Median observed price **{price_fmt(values.median())}**.")
        if len(values) > 1:
            st.write(f"Median absolute change between consecutive observations **{price_fmt(values.diff().abs().median())}**.")
        st.caption("Each dot is one recorded price. Consecutive observations can be several calendar days apart.")


def method_page(report):
    st.header("Model & Methodology")
    st.write("The primary forecast estimates a wholesale price for each of the seven calendar days following your observation.")
    with st.container(key="evaluation"):
        st.subheader("Historical test results")
        st.write("Mean absolute error (MAE) is the average size of a price error in LKR/kg. Smaller values indicate closer estimates.")
        names = {"persistence": "Persistence · carry the observed price forward",
                 report["selected_operational"]: "Price-only CatBoost", "weather_catboost": "Experimental weather CatBoost"}
        scores = report["test"]
        rows = [{"Model": names.get(name, name), "MAE (LKR/kg)": f"{m['mae']:.3f}",
                 "RMSE (LKR/kg)": f"{m['rmse']:.3f}", "WAPE (%)": f"{m['wape_pct']:.3f}",
                 "Direction correct (%)": f"{m['directional_accuracy_pct']:.2f}", "Test rows": f"{m['n']:,}"}
                for name, m in scores.items()]
        table(pd.DataFrame(rows), "Historical test results")
        improvement = scores["persistence"]["mae"] - scores[report["selected_operational"]]["mae"]
        st.write(f"The price-only model slightly outperformed persistence. Its average error was "
                 f"**{improvement:.3f} LKR/kg lower** on these historical observations.")
        st.caption("RMSE gives large errors more weight. WAPE expresses total absolute error as a percentage of total observed prices.")
    st.subheader("How the seven prices are generated")
    st.write("Regression estimates a number, here a price. CatBoost builds a sequence of small decision trees, "
             "each helping correct errors made by the earlier trees. The selected model uses the crop, observed price, "
             "calendar and forecast horizon to estimate the log ratio of the future price to the observed price. "
             "It converts that ratio back to LKR/kg. All seven days start from the same observation.")
    with st.expander("Training, model selection and validation"):
        st.write("Training used only targets observed before 2024. Depth-four CatBoost had the lowest 2024 validation "
                 "MAE among the price-only candidates. The final fit included observations through 2024. Testing used "
                 "origins in 2025–March 2026. Labels crossing the training or validation cutoffs were excluded.")
        table(pd.DataFrame([{"Candidate": name.replace("_", " "), "Validation MAE (LKR/kg)": f"{m['mae']:.3f}",
                             "Validation RMSE (LKR/kg)": f"{m['rmse']:.3f}", "Validation WAPE (%)": f"{m['wape_pct']:.3f}"}
                            for name, m in report["validation"].items()]), "Validation comparison")
        st.caption("Early test results had already been viewed before depth tuning ended. Overlapping forecasts share observations.")
    st.subheader("Interpreting the weather experiment")
    st.write("The experiment adds equally weighted rainfall and temperature from mapped cultivation districts. "
             "Historical evaluation used realized future weather. In use, the model receives an issued forecast with its own errors. "
             "Its historical score does not establish better real-world forecasts or a causal effect of weather.")
    st.subheader("Coverage and limitations")
    st.write("Price observations end in March 2026. Market shocks, transport costs and changes in supply can affect later prices. "
             "Evaluation includes only dates with recorded target prices. Future days may lack a market observation. "
             "The model supplies point estimates without calibrated uncertainty intervals.")
    st.caption("Sources · Supplied Dambulla wholesale prices, historical district weather, provisional crop–district mapping and saved evaluation report.")


try:
    mapping, prices, report = data_and_report()
except (OSError, ValueError) as exc:
    st.error(f"Project data or the saved evaluation report could not be read. {exc}")
    st.stop()

st.html("""
<header class="masthead"><p class="place">Dambulla Dedicated Economic Centre · Sri Lanka</p>
<h1>Dambulla Vegetable Price Intelligence</h1><p class="subtitle">Seven-Day Wholesale Vegetable Price Forecasting</p>
<p class="intro">Estimate the next seven days of Dambulla wholesale vegetable prices using machine learning.</p></header>
""")
forecast_tab, history_tab, method_tab = st.tabs(["Price Forecast", "Historical Insights", "Model & Methodology"], key="workspace")
with forecast_tab:
    forecast_page(mapping, report)
with history_tab:
    history_page(prices)
with method_tab:
    method_page(report)

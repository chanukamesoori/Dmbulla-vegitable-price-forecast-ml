"""Run python -m tests.browser_audit against a local Streamlit server.

Set TEST_APP_URL, CHROMIUM_PATH or UI_SCREENSHOT_DIR to override defaults.
"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from playwright.sync_api import expect, sync_playwright

from src.data import VEGETABLES, load_sources
from src.predict import predict
from src.validation import FORECAST_COLUMNS, validate_forecast


def download(page, label):
    with page.expect_download() as event:
        page.get_by_role("button", name=label).click()
    return event.value.path()


def select(page, label, value):
    field = page.get_by_role("combobox", name=label, exact=True)
    field.click()
    field.fill(value)
    expect(page.get_by_role("option", name=value, exact=True)).to_be_visible()
    field.press("Enter")
    expect(field).to_have_value(value)


def assert_fits(page):
    widths = page.evaluate("""() => [document.documentElement, document.querySelector('[data-testid="stMain"]')]
        .map(e => [e.scrollWidth, e.clientWidth])""")
    assert all(actual <= visible + 1 for actual, visible in widths), widths


def snapshot(page, target, name):
    folder = os.environ.get("UI_SCREENSHOT_DIR")
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        viewport = page.viewport_size
        height = round(target.bounding_box()["height"])
        page.set_viewport_size({"width": viewport["width"], "height": max(viewport["height"], height + 170)})
        page.mouse.move(0, 0)
        target.evaluate("e => e.scrollIntoView({block:'center',behavior:'instant'})")
        target.screenshot(path=str(Path(folder) / (name + ".png")), animations="disabled",
                          style='[data-testid="stHeader"], .plotly-notifier {visibility:hidden !important}')
        page.set_viewport_size(viewport)


def chart_traces(plot):
    return plot.evaluate("""e => e._fullData.map(t => ({
        name:t.name, y:Array.from(t.y), background:e._fullLayout.plot_bgcolor
    }))""")


def exercise(page, width, sample, mapping, prices, origin, upload):
    page.goto(os.environ.get("TEST_APP_URL", "http://127.0.0.1:8517"))
    button = page.get_by_role("button", name="Predict 7 days for Carrot")
    expect(button).to_be_visible()
    assert_fits(page)
    if width == 1440:
        snapshot(page, page.locator(".stMainBlockContainer"), "01-main-forecast")
    if width == 390:
        snapshot(page, page.locator(".stMainBlockContainer"), "05-mobile-forecast")
    button.click()
    expect(page.get_by_text("Enter the observed wholesale price in LKR/kg.")).to_be_visible()

    date = page.locator("input[type=date]")
    date.fill(str(origin.date()))
    date.dispatch_event("change")
    page.get_by_role("heading", name="Market observation").click()
    expect(page.get_by_text("Required dates · 04 Mar – 10 Mar 2026", exact=False)).to_be_visible()
    template = pd.read_csv(download(page, "Download CSV template"))
    assert len(template) == 63 and template.district.nunique() == 9
    assert template.date.nunique() == 7 and template.date.min() == "2026-03-04"
    assert template.iloc[:, 2:].isna().all().all()

    crops = ["Carrot", *[v for v in VEGETABLES if v != "Carrot"]]
    for crop in crops:
        if crop != "Carrot":
            page.get_by_text("Forecast inputs", exact=True).click()
            entry = page.locator(".st-key-entry")
            expect(entry).to_be_visible()
            entry.evaluate("""async e => { const panel=e.closest('details');
                if(panel) await Promise.allSettled(panel.getAnimations({subtree:true}).map(a=>a.finished)); }""")
            select(page, "Vegetable", crop)
        price = prices.loc[(prices.date == origin) & (prices.vegetable == crop), "price_lkr_kg"].item()
        field = page.locator("input[type=number]")
        field.fill(str(price))
        field.press("Tab")
        button = page.get_by_role("button", name=f"Predict 7 days for {crop}")
        if crop == "Carrot":
            button.click()
            expect(page.get_by_text("Upload a completed weather forecast CSV.", exact=False)).to_be_visible()
            page.locator("input[type=file]").set_input_files(upload)
            expect(page.get_by_text(upload.name, exact=False).first).to_be_visible()
        button.click()
        expect(page.get_by_role("heading", name=f"{crop} price forecast")).to_be_visible(timeout=15000)
        expected, _ = predict(crop, price, origin, sample, mapping, "catboost_d4")
        outlook = page.locator(".st-key-outlook")
        plot = outlook.locator(".js-plotly-plot").first
        outlook.evaluate("e=>e.scrollIntoView({block:'start'})")
        page.wait_for_function("""v=>document.querySelector('.st-key-outlook .js-plotly-plot')?._fullData
            ?.some(t=>t.name==='Price-only' && t.y[6]===v)""", arg=expected.predicted_price_lkr_kg.iloc[-1])
        traces = chart_traces(plot)
        assert all(t["background"] == "#ffffff" for t in traces)
        by_name = {t["name"]: t["y"] for t in traces}
        assert by_name["Observed"] == [price]
        np.testing.assert_array_equal(by_name["Price-only"], expected.predicted_price_lkr_kg)
        np.testing.assert_array_equal(by_name["Weather scenario"], expected.realized_weather_scenario_lkr_kg)
        expect(page.get_by_text(f"LKR {expected.predicted_price_lkr_kg.iloc[-1]:,.2f}/kg", exact=True).first).to_be_visible()
        if crop == "Carrot":
            toggle = outlook.get_by_role("button", name="□ Weather scenario")
            toggle.focus()
            toggle.press("Space")
            page.wait_for_function("""()=>document.querySelector('.st-key-outlook .js-plotly-plot')
                ?._fullData?.filter(t=>t.legendgroup==='realized_weather_scenario_lkr_kg').every(t=>!t.visible)""")
            toggle.press("Space")
            page.wait_for_function("""()=>document.querySelector('.st-key-outlook .js-plotly-plot')
                ?._fullData?.some(t=>t.name==='Weather scenario' && t.visible===true)""")
        forecast_table = page.get_by_role("table", name="Daily forecast values")
        cells = [row.locator("td").all_text_contents() for row in forecast_table.locator("tbody tr").all()]
        shown = pd.read_csv(download(page, "Download forecast CSV"), dtype=str)
        assert shown.columns.tolist() == forecast_table.locator("th").all_text_contents()
        assert shown.values.tolist() == cells
        raw = pd.read_csv(download(page, "Full-precision CSV"), parse_dates=["date"],
                          converters={col: float for col in expected.select_dtypes("floating")})
        pd.testing.assert_frame_equal(raw, expected, check_exact=True, check_dtype=False)
        weather = page.locator(".st-key-weather")
        rain = weather.locator(".js-plotly-plot").first
        weather.evaluate("e=>e.scrollIntoView({block:'start'})")
        expect(rain).to_be_visible()
        relevant = sample[sample.district.isin(mapping.loc[mapping.vegetable == crop, "district"])]
        daily = relevant.groupby("date").precipitation_mm.mean()
        np.testing.assert_array_equal(chart_traces(rain)[0]["y"], daily)
        district_rows = relevant.groupby("district").agg(rain=("precipitation_mm", "sum"), temp=("temperature_mean_c", "mean"))
        vals = weather.locator("dd").all_text_contents()
        assert vals == [str(len(district_rows)), f"{district_rows.rain.mean():.1f} mm", f"{relevant.temperature_mean_c.mean():.1f} °C"]
        expected_rows = [[d, f"{r.rain:.2f}", f"{r.temp:.2f}"] for d, r in district_rows.iterrows()]
        assert [r.locator("td").all_text_contents() for r in weather.locator("tbody tr").all()] == expected_rows
        assert_fits(page)
        if crop == "Carrot" and width == 1440:
            snapshot(page, page.locator(".st-key-result-summary"), "02-prediction-results")
            snapshot(page, weather, "03-weather-insights")
        print(f"{width}px {crop}: both models, tables, weather and both CSVs passed", flush=True)

    page.get_by_role("tab", name="Historical Insights").click()
    expect(page.get_by_text("Historical minimum", exact=True)).to_be_visible()
    select(page, "Vegetable", "Tomato")
    select(page, "Date range", "Last 90 days")
    recent = prices[prices.vegetable == "Tomato"]
    recent = recent[recent.date >= recent.date.max() - pd.Timedelta(days=89)].sort_values("date")
    hist = page.locator(".st-key-history")
    hist_plot = hist.locator(".js-plotly-plot").first
    hist.evaluate("e=>e.scrollIntoView({block:'start'})")
    page.wait_for_function("""length=>document.querySelector('.st-key-history .js-plotly-plot')?._fullData
        ?.some(t=>t.name==='Tomato' && t.y.length===length)""", arg=len(recent))
    expect(hist.get_by_text(f"{len(recent):,}", exact=True)).to_be_visible()
    np.testing.assert_array_equal(chart_traces(hist_plot)[0]["y"], recent.price_lkr_kg)
    assert_fits(page)
    if width == 1440:
        snapshot(page, hist, "04-historical-insights")
    page.get_by_role("tab", name="Model & Methodology").click()
    for value in ["47.820", "47.572", "47.047"]:
        expect(page.get_by_role("table", name="Historical test results").get_by_text(value, exact=True)).to_be_visible()
    assert_fits(page)
    page.get_by_role("tab", name="Price Forecast").click()
    expect(page.get_by_role("heading", name="Tomato price forecast")).to_be_visible()
    page.get_by_text("Forecast inputs", exact=True).click()
    page.locator("input[type=file]").set_input_files({"name": "invalid.csv", "mimeType": "text/csv", "buffer": b"bad"})
    expect(page.get_by_text("invalid.csv", exact=False).first).to_be_visible()
    page.get_by_role("button", name="Predict 7 days for Tomato").click()
    expect(page.get_by_text("Use exactly six columns", exact=False)).to_be_visible()
    expect(page.get_by_role("button", name="Download forecast CSV")).to_have_count(0)


def main():
    prices, weather, mapping = load_sources()
    origin = pd.Timestamp("2026-03-03")
    replay = weather[weather.date.between("2026-03-04", "2026-03-10")][list(FORECAST_COLUMNS)]
    with TemporaryDirectory() as temp, sync_playwright() as engine:
        upload = Path(temp) / "historic-replay.csv"
        replay.to_csv(upload, index=False)
        sample = validate_forecast(upload.read_bytes(), origin, mapping.district.unique())
        browser = engine.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH"))
        for width, height in [(1440, 900), (768, 1024), (390, 844), (320, 740)]:
            page = browser.new_page(viewport={"width": width, "height": height},
                                    is_mobile=width <= 390, has_touch=width <= 768,
                                    color_scheme="dark" if width in (1440, 320) else "light")
            page.route("**/*", lambda route: route.continue_() if urlparse(route.request.url).scheme in
                       {"blob", "data"} or urlparse(route.request.url).hostname in {"localhost", "127.0.0.1"}
                       else route.abort())
            exercise(page, width, sample, mapping, prices, origin, upload)
            page.close()
        browser.close()


if __name__ == "__main__":
    main()

"""Run from project root with python -m tests.browser_audit against the local server."""
import os
from tempfile import TemporaryDirectory
from pathlib import Path
from urllib.parse import urlparse
import numpy as np
import pandas as pd
from playwright.sync_api import sync_playwright
from src.data import VEGETABLES, load_sources
from src.predict import predict
from src.validation import FORECAST_COLUMNS

def main():
    prices, weather, mapping = load_sources()
    origin = pd.Timestamp("2026-03-03")
    sample = weather[weather.date.between("2026-03-04","2026-03-10")][list(FORECAST_COLUMNS)]
    with TemporaryDirectory() as directory, sync_playwright() as engine:
        upload = Path(directory) / "historic-replay.csv"
        sample.to_csv(upload, index=False)
        browser = engine.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH"))
        for width, height in [(1440,900),(390,844)]:
            page = browser.new_page(viewport={"width":width,"height":height})
            page.route("**/*",lambda route: route.continue_() if urlparse(route.request.url).scheme in {"blob","data"} or urlparse(route.request.url).hostname in {"localhost","127.0.0.1"} else route.abort())
            page.goto(os.environ.get("TEST_APP_URL", "http://127.0.0.1:8517"))
            page.locator("input[type=date]").fill(str(origin.date()))
            page.locator("input[type=date]").dispatch_event("change")
            for crop in ["Carrot",*[v for v in VEGETABLES if v!="Carrot"]]:
                price = prices.loc[(prices.date==origin)&(prices.vegetable==crop),"price_lkr_kg"].item()
                combo = page.get_by_role("combobox").first
                if combo.input_value()!=crop:
                    combo.click()
                    combo.fill(crop)
                    combo.press("Enter")
                    page.wait_for_timeout(450)
                price_field=page.locator("input[type=number]")
                price_field.fill(str(price))
                price_field.press("Tab")
                page.wait_for_timeout(700)
                if crop == "Carrot":
                    page.locator("input[type=file]").set_input_files(upload)
                page.get_by_text("historic-replay.csv",exact=False).first.wait_for(timeout=8000)
                page.wait_for_timeout(700)

                page.get_by_role("button",name="Predict 7 days").click()
                try:
                    page.get_by_text(f"{crop} · 2026-03-04 to 2026-03-10",exact=False).first.wait_for(timeout=8000)
                except Exception:
                    print(page.locator("body").inner_text(), flush=True)
                    raise
                plot=page.locator(".js-plotly-plot").first
                plot.wait_for()
                page.locator(".js-plotly-plot").nth(1).scroll_into_view_if_needed()
                page.locator(".js-plotly-plot").nth(1).wait_for()
                expected,_=predict(crop,price,origin,sample,mapping,"catboost_d4")
                plotted = plot.evaluate("(chart) => Array.from(chart._fullData[1].y)")
                np.testing.assert_allclose(plotted, expected.predicted_price_lkr_kg)
                page.get_by_text(f"LKR {expected.predicted_price_lkr_kg.iloc[-1]:,.2f}/kg",exact=True).first.wait_for()
                page.get_by_text("Mean forecast temperature",exact=True).wait_for()
                with page.expect_download() as download:
                    page.get_by_role("button",name="Download seven-day predictions").click()
                saved=pd.read_csv(download.value.path(),parse_dates=["date"])
                pd.testing.assert_frame_equal(saved,expected,check_dtype=False)
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
                print(width,crop,len(saved),"verified",flush=True)
            invalid = Path(directory) / "invalid.csv"
            invalid.write_text("bad")
            page.locator("input[type=file]").set_input_files(invalid)
            page.get_by_text("invalid.csv",exact=False).first.wait_for()
            page.wait_for_timeout(650)
            page.get_by_role("button",name="Predict 7 days").click()
            page.get_by_text("Use exactly six columns",exact=False).wait_for()
            assert page.get_by_role("button",name="Download seven-day predictions").count()==0
            page.get_by_text("Historical insights",exact=True).first.click()
            page.get_by_text("Historical minimum",exact=True).wait_for()
            page.get_by_text("About the model",exact=True).first.click()
            page.get_by_text("Historical test results",exact=True).wait_for()
            page.close()
        browser.close()

if __name__=="__main__":
    main()

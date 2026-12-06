# Dambulla dashboard redesign

7 December 2026 · Streamlit 1.68.0 · Plotly 7.2.0

The dashboard now presents both seven-day trajectories from one market observation, identifies how the weather scenario was evaluated, and makes the underlying daily prices available in a readable table. The before-and-after replay produced identical numerical results for all seven crops.

## Original interface audit

| Area | Finding before implementation |
| --- | --- |
| Contrast | A dark browser preference gave native labels RGB(237, 235, 232) on a pale custom page. The template and upload controls also mixed light and dark styling. The local browser reproduced the problem. |
| Forecast chart | The observation was an isolated diamond. The main chart showed only the primary trajectory. The weather estimates required opening a separate table. |
| Inputs and results | The upload guide, template and uploader were separated. The user had to scroll past the entire input area to revisit results. Weather metrics inherited native styling that conflicted with the page. |
| History and evaluation | History had no date-range filter. A continuous line connected intermittent observations. Evaluation tables used implementation names and inconsistent precision. |
| Tables and small screens | The result grid omitted the weather estimate and used different columns and precision from the download. The existing browser audit covered two widths and the primary curve. |

The hosted app and the original local app both showed “Build a seven-day outlook” and “Prepare your weather file.” The supplied attachment contained the written brief. The comparison used the running interface.

## Changes in the dashboard

- **Forecast inputs.** A compact masthead and three keyboard-navigable tabs organize the app. The crop, price and date sit beside the dated template and upload control. The upload panel states nine districts, seven dates, 63 rows, Celsius, millimetres and the existing 100 KB limit. A successful calculation collapses the inputs. Reopening the panel preserves the observation and uploaded file.
- **Forecast results.** Four cards show the observed price, primary day-seven price, percentage change and expected direction. The light Plotly chart uses a diamond for the observation, solid circles for primary prices and dashed open squares for the experimental scenario. Separate dotted connectors reach day one without adding a day-zero model output. Each series has a keyboard-operable visibility control and dated hover values.
- **Exports.** The six-column daily table names its units and both change definitions. “Download forecast CSV” reproduces the displayed headings, signs, dates and two-decimal values. “Full-precision CSV” preserves the existing machine-readable schema, values and filename convention. If the experimental artifact is unavailable, the primary results remain usable.
- **Weather.** The seven-day rainfall card averages district totals. The bar chart averages district precipitation on each date. The comparison table gives the total rainfall and mean temperature for each district. The district list and mapping note explain the limits of the production-area proxy.
- **History.** Crop and date selection update the observations, minimum, maximum, coverage, median and median absolute change together. Dots mark recorded prices, including isolated observations. The app handles custom windows with one or zero observations and identifies March 2026 as the end of the data.
- **Methodology.** The page explains regression, direct seven-day prediction, CatBoost, chronological selection and testing, the weather experiment and the limits of the backtest. Validation comparisons remain available below the test results.

## Accessibility and responsive verification

The native Streamlit theme defines the widget surfaces, text, links and focus accent. Page styles handle the masthead, responsive cards and table layout. Explicit Plotly backgrounds, text and grid colors keep charts legible. The caption style overrides Streamlit’s inherited 60% opacity. Prices and directions use text and symbols as well as color.

| Rendered text sampled in Chromium | Contrast ratio |
| --- | ---: |
| Crop, observed price and observation date labels | 13.61:1 |
| File upload label on the tinted panel | 12.30:1 |
| Required dates and upload-limit caption | 5.98:1 |
| Selected navigation tab | 6.59:1 |
| Predict button | 7.04:1 |
| Template and result download buttons | 13.34:1 |
| Date-input tooltip | 12.73:1 |
| Weather metric value | 12.11:1 |
| Comparison table column header | 9.08:1 |

These samples exceed the WCAG AA 4.5:1 target for normal text. Measurements used rendered foreground and background colors and checked ancestor opacity. The browser audit included both light and dark OS preferences with the app’s light theme. On narrow screens, the form and cards stack, navigation wraps, and wide tables scroll within labelled, keyboard-focusable regions. The document and the Streamlit main scroll container stayed within the viewport on all tested layouts.

## Test evidence

| Check | Result |
| --- | --- |
| Project test suite | 31 passed using the pinned environment. The suite also passed in a checkout of public main with the redesigned files applied. |
| Before-and-after numerical replay | Captured all seven result frames before editing. Replayed the same observations and district weather afterward. All 49 dated rows matched exactly, including both model outputs and both percentage changes. |
| Browser prediction workflow | 28 runs across seven crops at 1440×900, 768×1024, 390×844 and 320×740. Each included price/date entry, file upload, both model curves, day-seven price, daily table and district aggregates. |
| CSV downloads | 28 display downloads matched the table cells and headers. All 28 full-precision downloads matched direct inference. The dated template contained 63 rows across nine districts and seven days. |
| Errors and state | Missing price and missing upload produced guidance. Replacing a good file with malformed CSV produced the six-column validation error and removed the stale download. A separate Streamlit test simulated a missing weather artifact and verified the primary result and explanatory message. |
| Navigation and filters | Switched tabs with an existing prediction, changed historical crop and date range, compared plotted points with source observations, and read all three test MAEs. Custom-window checks covered a single observation, an empty day and an incomplete range. |
| Chart controls | Toggled the weather scenario with the keyboard, verified trace visibility, deselected all series and restored a series. Inspected a real 320px chart and five saved screenshots. |
| Public repository layout | Tested a checkout of public main at commit `9b3ed23`, launching the nested entrypoint from the repository root. Browser verification ran locally with external browser requests blocked. |

The browser fixture used the actual prices recorded on 3 March 2026 and historical district weather for 4–10 March as a replay input. For example, Carrot started at LKR 205.00/kg and the primary day-seven estimate was LKR 186.93/kg, a change of −8.82%.

### Historical scores

| Model | Test MAE (LKR/kg) |
| --- | ---: |
| Persistence | 47.820 |
| Price-only CatBoost | 47.572 |
| Experimental weather CatBoost | 47.047 |

The saved evaluation report contains 8,525 test rows per model. Price-only CatBoost improved MAE by 0.248 LKR/kg relative to persistence. The weather model saw realized future weather in that evaluation. Its performance with issued forecasts remains unmeasured. [Saved evaluation report](evaluation.json)

### Screenshots

- [Main forecast page](ui_screenshots/01-main-forecast.png)
- [Prediction results and both trajectories](ui_screenshots/02-prediction-results.png)
- [Weather outlook and district comparison](ui_screenshots/03-weather-insights.png)
- [Filtered historical insights](ui_screenshots/04-historical-insights.png)
- [Mobile forecast workflow at 390px](ui_screenshots/05-mobile-forecast.png)

The PNGs are browser captures of the relevant sections. The capture height expands to include each section at its tested width.

## Reproduce locally

From the app directory, use the project’s pinned Python environment.

```bash
python -m pytest -q tests
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8517
```

In a second terminal with the project dependencies, Playwright and Chromium installed, run the browser audit. Set `CHROMIUM_PATH` if using a separate Chromium executable. Set `UI_SCREENSHOT_DIR=reports/ui_screenshots` to refresh the five captures.

```bash
TEST_APP_URL=http://127.0.0.1:8517 python -m tests.browser_audit
```

The named local checkout contains an earlier source release under `reports/dambulla_source_release/`. Running pytest with the explicit `tests` path avoids a duplicate module-name collision during recursive collection there.

## GitHub handoff

| Changed file | Purpose |
| --- | --- |
| `app.py` | Dashboard workflow, charts, tables, history and explanations |
| `dashboard.css` | Responsive layout, metric typography, focus indicators and contrast |
| `.streamlit/config.toml` | Native light theme |
| `.gitignore` | Local checkout exception to track the theme while continuing to ignore other Streamlit settings |
| `tests/browser_audit.py` | Four-width integration test and optional screenshot capture |
| `reports/UI_REDESIGN_REPORT.md` | Audit, verification and handoff |
| `reports/ui_screenshots/*.png` | Five screenshots listed above |

The named local checkout’s `origin` points to a different repository. The commands below start from the requested public repository’s current main branch. Its app is under `Dambulla_ML_Complete_Source_Code/`. Streamlit reads configuration from the launch directory, so the commands copy the theme to both the repository root and the app directory. The public checkout does not need the local ignore-file exception.

Run this Bash block to prepare and push the review branch. It copies only the redesign deliverables.

```bash
(
  set -eu
  source_dir="$HOME/Desktop/Dambulla Vegetable Price Predictor/dambulla_intelligence"
  publish_dir="$(mktemp -d -t dambulla-ui-publish.XXXXXX)"
  git clone --branch main --single-branch https://github.com/chanukamesoori/Dmbulla-vegitable-price-forecast-ml.git "$publish_dir"
  cd "$publish_dir"
  git switch -c ui/dashboard-redesign
  app_dir=Dambulla_ML_Complete_Source_Code
  rsync -aR -- \
    "$source_dir/./app.py" "$source_dir/./dashboard.css" \
    "$source_dir/./.streamlit/config.toml" "$source_dir/./tests/browser_audit.py" \
    "$source_dir/./reports/UI_REDESIGN_REPORT.md" "$source_dir/./reports/ui_screenshots/" \
    "$app_dir/"
  install -Dm644 "$source_dir/.streamlit/config.toml" .streamlit/config.toml
  git add -- .streamlit/config.toml "$app_dir/app.py" "$app_dir/dashboard.css" \
    "$app_dir/.streamlit/config.toml" "$app_dir/tests/browser_audit.py" \
    "$app_dir/reports/UI_REDESIGN_REPORT.md" "$app_dir/reports/ui_screenshots"
  git diff --cached --check
  git diff --cached --stat
  git commit -m "Redesign and verify the Dambulla forecasting dashboard"
  git push -u origin ui/dashboard-redesign
)
```

Open the review using the authenticated GitHub CLI. After review, the second command merges the branch into main.

```bash
gh pr create --repo chanukamesoori/Dmbulla-vegitable-price-forecast-ml \
  --base main --head ui/dashboard-redesign \
  --title "Redesign the Dambulla forecasting dashboard" \
  --body "Updates the Streamlit dashboard and accessibility, preserves forecast outputs, and includes the four-width browser audit and screenshots."
gh pr merge ui/dashboard-redesign --repo chanukamesoori/Dmbulla-vegitable-price-forecast-ml --merge
```

## Remaining limits

The mobile checks used Chromium touch emulation. Physical devices, Safari, Firefox, screen readers and a formal WCAG audit remain untested. The replay verifies software behavior. Field forecast accuracy, supply-route attribution and uncertainty-interval calibration remain open questions. Verification of the redesign was local, including the copy arranged as public main. Publication and deployment are pending the owner’s decision.

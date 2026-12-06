# Sri Lanka Dambulla Vegetable Price Forecasting Dataset (2016–2026)

This dataset supports research on seven-day wholesale vegetable price forecasting at the Dambulla Dedicated Economic Centre in Sri Lanka. It covers Beans, Brinjal, Cabbage, Carrot, Pumpkin, Snake gourd and Tomato.

The supervised panel contains **67,308 examples derived from 15,177 observed prices**. Each row pairs a vegetable’s observed price on a forecast origin date with its observed price one to seven calendar days later. Calendar features support direct regression with CatBoost and other traditional machine learning models. Historical weather from nine districts supports retrospective weather–price experiments.

## Intended uses

- Agricultural price forecasting and time-series machine learning research
- Regression benchmarking against a persistence baseline
- Analysis of associations between district weather and wholesale prices
- Educational machine learning projects

## Scope and origin

The four CSV files in `data/raw/` are unmodified copies of the files supplied for this project. The original collecting organizations, licenses and redistribution rights are **not verified** from the files. The price data is described as Dambulla wholesale observations, and the weather data contains representative district grid locations. These are project-supplied records, not a verified real-time feed. Do not publish the source files until provenance and permissions are established.

| File | Rows | Dates | Use |
| --- | ---: | --- | --- |
| `prices.csv` | 15,177 | 2016-08-01 to 2026-03-10 | Observed wholesale price in LKR/kg for seven vegetables |
| `historical_weather.csv` | 33,498 | 2016-01-01 to 2026-03-10 | Daily district weather observations / historical grid values for nine districts |
| `crop_district_mapping.csv` | 21 | No dates | Three provisional cultivation districts per vegetable |
| `forecast_7day_UPLOAD_TEMPLATE.csv` | 63 | 2026-12-07 to 2026-12-13 | Blank illustrative upload template, not forecast observations |

## Cleaning and validation

`src/data.py` checks schemas, positive finite prices, duplicate crop-date and district-date keys, missing weather fields, temperature order, nonnegative precipitation and mapping coverage. The original files are preserved. `src/features.py` joins prices to **observed** target prices on exact target dates. It does not impute missing market-day targets. The resulting `data/processed/supervised_panel.csv` has 67,308 horizon rows.

Missing exact-date price targets by horizon out of 15,177 possible origins per horizon: day 1 **4,106**, day 2 **7,086**, day 3 **7,213**, day 4 **7,172**, day 5 **7,086**, day 6 **4,387**, day 7 **1,881**. These counts include records near the end of the source period with no later observed target. The number of usable target rows differs by horizon and can bias interpretation toward market observation days.

The district mapping labels its basis as a HARTI 2018/19 Maha cultivated-area proxy. That basis has not been independently checked here and does not establish supply routes or district shares for the Dambulla market. All mapped districts receive equal weight in weather features.

## Limitations

Prices are available on intermittent market dates. Evaluation therefore measures performance only where an actual target price exists. Weather measurements represent selected district grid locations. Individual farm conditions and supply routes to Dambulla remain unverified.

**Weather for days after the forecast origin was observed later.** These features support retrospective scenarios. Evaluating a weather-driven forecast requires weather predictions that were available when the original price was observed. Historical scores alone cannot establish future price accuracy or a causal effect of weather on prices.

## Reproducibility

SHA-256 checksums and software versions are recorded in `reports/evaluation.json`. A clean build runs `python -m src.train` using the pinned `requirements.txt`. Random seed: 42. All source files are copied unchanged into `data/raw/`.


## Supervised panel columns

| Column | Definition |
| --- | --- |
| origin_date, vegetable, price_lkr_kg | Local observation date, crop name and wholesale price in LKR per kg |
| horizon, target_date, target_price | Calendar lead in days, date reached and recorded label in LKR per kg |
| origin_dow, target_dow | Weekday at origin and target, Monday 0 through Sunday 6 |
| month_sin, month_cos | Sine and cosine of target day of year using a 365.25-day cycle |
| year | Target calendar year |
| rain_target_mm | Target-day mean rainfall across mapped districts in mm |
| rain_cumulative_mm | Sum of daily district means from origin + 1 through target, in mm |
| temperature_mean_c | Mean across mapped districts and the same days, in °C |

The last three columns contain realized weather in the historical panel. The training script derives the log price ratio from the two observed prices after splitting.

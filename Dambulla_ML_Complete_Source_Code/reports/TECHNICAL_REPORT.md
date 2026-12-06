# Technical project report

## Research question

Can a seven-day Dambulla wholesale price outlook be generated from one observed price and calendar context, and does realized future weather add retrospective signal? Seven crops are supported. The app requires no historical price upload.

## Data and supervised task

The supplied source contains 15,177 price records from August 2016 through March 2026 and 33,498 nine-district weather records. Prices are intermittent, so each origin/horizon pair is retained only when a price was actually observed on `origin date + horizon days`. No next-record-as-next-day substitution or interpolated target is used. The resulting supervised panel has 67,308 rows. Exact-date target attrition is documented in the data card.

For each horizon `h = 1..7`, the target is `log(observed_target_price / current_observed_price)`. After predicting the log ratio, the application multiplies the current price by its exponential. Inputs are vegetable, current price, horizon, origin and target day of week, target seasonal sine/cosine and year. No previous price lags or future price features enter training or inference. One pooled direct model has `h` as a feature, so all seven predictions are made independently from one observed origin.

The weather experiment additionally uses equally weighted mapped-district mean rainfall on the target day, cumulative mean rainfall from origin+1 through target day, and mean temperature across that same period. `src/features.py` generates the identical definitions for historical training and uploaded forecast inference. The crop mapping is a national cultivated-area proxy, not verified market supply weights.

## Split, selection and implementation

Training target dates end before 2024-01-01 (51,505 rows). Validation origins start in 2024 and target dates end before 2025-01-01 (7,138 rows). Final development targets end before 2025-01-01; test origins start in 2025 (8,525 rows, through 2026-03-10). Since labels can extend up to seven days, training/validation and development/test boundaries are purged by target-date eligibility. The selection code ranks candidates using validation MAE. Initial test results had already been viewed before depth tuning was completed, so the final period is an exposed historical comparison. Overlapping origins and horizons still make row errors correlated; these metrics are descriptive, not independent-sample uncertainty estimates.

Compared candidates: persistence, ordinary linear regression, ridge (`alpha=100`), random forest (70 trees, minimum leaf 20), histogram gradient boosting (150 iterations, 15 leaves), and CatBoost (300 iterations, learning rate 0.04, L2 leaf regularization 10, depths 4/5/6). One-hot encoding and standardization are fitted on training only via scikit-learn pipelines. Selection uses 2024 validation MAE. The chosen operational model is **CatBoost depth 4**. A separate CatBoost depth-5 model is trained with realized future weather. Random seed is 42. `reports/evaluation.json` records software versions and source checksums; saved artifacts are in `models/`.

## Results

| Model | Validation MAE | Test MAE | Test RMSE | Test WAPE | Test directional accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Persistence | 46.579 | 47.820 | 75.427 | 20.400% | 8.04% |
| CatBoost depth 4, price-only | 44.910 | 47.572 | 74.388 | 20.294% | 52.50% |
| CatBoost depth 5, realized weather scenario | 44.864 | 47.047 | 73.268 | 20.070% | 52.06% |

Test values in the table should be checked against `reports/evaluation.json`, which is the machine-generated source of truth. Directional accuracy counts exact no-change as a separate direction; a persistence forecast therefore scores low on that metric when the observed target differs. WAPE is sum of absolute errors divided by sum of absolute actual prices, with zero-denominator handling in code. Grouped metrics for crop, horizon, price quartile and changes of at least 20% appear in the JSON and charts. A small 0.248 LKR/kg overall MAE gain over persistence on the test period does not establish stable superiority across market regimes.

## Weather validity and limitations

Historical weather observed on a future target date was unavailable at the original price observation date. It is thus an **oracle-weather scenario**, even if the app later accepts a genuine user forecast. Errors in actual weather forecasts can alter its price outputs. Open-Meteo's [Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) documents archived forecast lead times and coverage mostly from January 2024. Its [Single Runs API](https://open-meteo.com/en/docs/single-runs-api) exposes specific archived model runs with model-dependent coverage. The audit retrieved seven days of hourly data at all nine district coordinates for one run. Early ECMWF coverage includes hindcasts. Historical decision times and contemporaneous forecast availability remain unverified. No issued-forecast evaluation or prospective live performance is claimed.

The historical price dataset ends in March 2026. Observations dated after March 2026 are outside the source date range, so data drift and price shocks may reduce reliability. The model has no supply volume, transport, policy or holiday inputs. The forecast date may fall on a day without market trading; the app still returns a model estimate and marks the observed starting point separately. Prediction intervals are omitted because they have not been calibrated. District weights are equal because actual Dambulla supply shares were not established. Historical association does not establish causal weather effects.

## References

- Prokhorenkova et al. (2018), [CatBoost: unbiased boosting with categorical features](https://proceedings.neurips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html), NeurIPS 31.
- Hyndman and Athanasopoulos, [Forecasting: Principles and Practice, time series cross-validation](https://otexts.com/fpptr/tscv.html). The present project uses a fixed chronological validation/test split rather than full rolling-origin cross-validation.
- [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) and [Single Runs API](https://open-meteo.com/en/docs/single-runs-api), for prospective archive work.
- Project-supplied CSV files, provenance and licensing not independently verified. See `reports/DATA_CARD.md`.


## Application and delivery

Streamlit loads frozen artifacts and accepts a crop, observed price and date, and a district forecast file. Users can compare the main price-only chart with the experimental estimate, explore historical prices, and export daily results. The verified deployment scope is localhost. The public repository, dataset and deployment URLs required for marking are outstanding. The independent paired error analysis and archive feasibility assessment are in SCIENTIFIC_VALIDITY_AUDIT.md.

## Implementation resources

The application uses [Streamlit](https://docs.streamlit.io/), [Plotly](https://plotly.com/python/), [pandas](https://pandas.pydata.org/docs/), [NumPy](https://numpy.org/doc/), [scikit-learn](https://scikit-learn.org/stable/), [CatBoost](https://catboost.ai/docs/) and [joblib](https://joblib.readthedocs.io/). Audit and presentation tooling uses [pytest](https://docs.pytest.org/), [Playwright](https://playwright.dev/python/), [Matplotlib](https://matplotlib.org/) and [ReportLab](https://docs.reportlab.com/). OpenAI Codex assisted with implementation, testing and report preparation. The student should verify the work and confirm permitted assistance with the course team.

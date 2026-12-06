# Scientific validity audit · frozen artifact replay

Using the supplied raw CSVs, the audit independently enumerated seven exact calendar leads per crop observation and retrieved labels by crop and date. Replacing row-based rolling aggregation with explicit day-offset lookups reproduced every persisted feature and target across all 67,308 panel rows to numerical tolerance. The saved price-only model receives exactly eight crop, price and calendar fields. The scenario adds three future-weather fields. For each model the audit directly computed current price × exp(predicted log ratio) and matched every rounded metric in evaluation.json. All 8,525 logged primary predictions matched. Models and historical evaluation files were preserved.

| Model on the same rows | MAE (LKR/kg) | RMSE (LKR/kg) | WAPE | Three-way direction |
|---|---:|---:|---:|---:|
| Persistence | 47.820 | 75.427 | 20.400% | 8.04% |
| Price-only CatBoost, depth 4 | 47.572 | 74.388 | 20.294% | 52.50% |
| Realized-weather CatBoost, depth 5 | 47.047 | 73.268 | 20.070% | 52.06% |

Persistence always predicts unchanged, so its directional accuracy equals the unchanged-label share. A direction score around 52% cannot establish useful trading skill. No price interval has been calibrated.

## Time and dependence

The training cut is based on labels before 2024. Validation uses 2024 origins and labels before 2025. The frozen estimators use development labels before 2025. Test origins begin in 2025, with observed targets through 10 March 2026. Both boundary inequalities passed. There is no blanket seven-day embargo. Some origins near each boundary retain short leads. No future price or hidden price lag enters either estimator. The initial build inspected test scores before the final depth comparison. Selection code uses validation MAE, but this period is already exposed. All audit comparisons are exploratory.

The 8,525 test rows cover 276 origin dates and only 1,924 distinct crop/target-date prices. A paired circular bootstrap resampled 14-day calendar blocks including all crops and leads, 2,000 replicates, seed 42. The 2.5th–97.5th percentiles for the price-only MAE advantage were −1.66 to +1.87 LKR/kg. The point estimate of +0.248 LKR/kg (0.52%) can change sign under resampling. Block length and stationarity are assumptions. This interval describes average error differences, never uncertainty for an individual prediction.

## Why the gain is small

On 5,164 test rows with moves below 20%, persistence MAE was 21.111 and price-only MAE was 23.906. On the remaining 3,361 large moves the corresponding values were 88.857 and 83.932. The two effects mostly cancel. These groups use the eventual target and cannot be selected at forecast time. Primary MAE rises from 33.476 on day 1 to 58.532 on day 7. Persistence wins on days 1 and 2. Primary gains concentrate in Beans and Carrot, with losses for Brinjal, Pumpkin and Tomato. The largest individual price observations are adjacent January 2024 Carrot quotes (peak 1,950), which were retained without assuming a recording error. No independent market-shock attribution is available.

Median input price rose from 105 in training to 195 in test. The primary model's development-fit MAE of 23.823 and test MAE of 47.572 combine possible overfitting with a shift in price scale and period. WAPE rose from 17.097% to 20.294%. Test MAE reaches 89.431 in the highest price quartile compared with 17.763 in the lowest. Average prediction minus actual is negative at every horizon. Quarter 2 has primary MAE 65.991 versus 33.494 in quarter 3. Quarters pool partial years. CatBoost feature importance assigns 40.7% to current price in the primary model. These model-dependent importances describe fitted splits. They do not estimate causal effects.

## Weather and operational validity

Three proxy districts per crop receive equal weight. For each lead h, the scenario uses mapped-district mean rain on day h, cumulative daily mean rain on days 1…h and period-average mean temperature. Min/max temperatures validate input relationships. A rainfall perturbation changed the scenario while leaving all seven primary prices exactly unchanged. CSV validation enforces the complete nine-district grid immediately after the observed price date. Test and training median daily rain were 2.67 and 2.60 mm and median period temperature 23.02 and 23.00 °C. This comparison covers realized weather only.

At matched depth 5 the validation MAE was 45.052 without weather and 44.864 with realized weather. The 0.525 LKR/kg difference between the two frozen models on test combines weather and a depth difference. It cannot be attributed entirely to weather. Crops, horizon, season and price tables including counts, signed bias and 90th-percentile absolute error are in audit_evidence.json.

A Single Runs API probe retrieved the 1 January 2025 00 UTC ECMWF run for all nine supplied locations. Each location returned 168 complete hourly temperature/precipitation pairs for 2–8 January in Asia/Colombo. The daily endpoint rejected the UTC run under Colombo time. Hourly retrieval worked. This establishes technical sample coverage. The provider identifies the early ECMWF archive as cycle 49R1 hindcasts. Initialisation time also precedes release, and the price source records dates without observation times. These facts prevent treating that replay as verified contemporaneous information. Other single-run models generally start after the price record ends. Fixed-lead series can combine different runs within a daily aggregation. For operational validation, lock an origin cutoff, verify issue and availability logs, one model/run per origin, district grid and local-day accumulation boundaries, then score on a fresh period. [Single Runs API](https://open-meteo.com/en/docs/single-runs-api) · [Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api).

Source checksums matched. The nine districts cover all 3,722 weather dates without duplicate keys or gaps. Min/max temperatures span 5.3–39.3 °C and maximum daily precipitation is 308.5 mm. Price counts vary from 2,155 to 2,177 per crop. Of 106,239 potential leads, 38,931 lack an exact observed target, including leads beyond the record. These were omitted. Error estimates therefore apply to observed market dates. Future outcomes, supplier shares and data-collection provenance remain unverified.

Reproduce locally with `python -m src.audit_evidence`. The separate `python -m src.archive_probe` command requires internet access and checks one archived run.

# Dambulla Vegetable Price Intelligence

Private CM3720 assessment package. The Streamlit app predicts seven calendar-day wholesale prices for seven Dambulla vegetables. It ships with the frozen price-only and experimental scenario models, local source inputs, the supervised panel, the dated upload template and evaluation evidence. Confirm permissions before external distribution.

## Install and launch

From this extracted directory with Python 3.14 and uv installed:

```sh
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Standard pip also accepts requirements.txt. For hosting use app.py as the Streamlit entry point, the pinned requirements and compatible Python. No credentials or weather API connection are needed for inference.

Select a crop, enter its observed LKR/kg wholesale price and date, then download the dated template. Fill nine districts for each of the next seven dates and upload the CSV. Select Predict 7 days. The main forecast uses price and calendar inputs. The weather upload drives a separately labelled experimental scenario.

## Data and model reproduction

The original CSVs are under data/raw. Dates are local Sri Lankan calendar dates. The final dataset in data/processed/supervised_panel.csv is byte-identical to FINAL_DATASET.csv in the outer submission folder. The two saved pipelines are in models/. Model metadata, split rules, seed, source checksums, row-level predictions and comparison metrics are in reports/ and src/train.py.

Run `.venv/bin/python -m pytest -q` for model and validation tests. Run `.venv/bin/python -m src.audit_evidence` to independently reconstruct all rows and replay frozen scores. For optional retraining, work in a disposable copy and run `.venv/bin/python -m src.train`; this replaces the artifacts there. src/features.py constructs exact-date targets from supplied observations. src/make_artifacts.py generates historical figures/slides. To run the optional browser tests install Playwright and Chromium, start the app, and set TEST_APP_URL to the local server URL.

## Public links

GitHub repository: https://github.com/chanukamesoori/Dmbulla-vegitable-price-forecast-ml

Published dataset: https://www.kaggle.com/datasets/chanukarathnayaka/dambulla-vegetable-price-forecasting-dataset

Deployed application: https://dambulla-vegetable-price-ml.streamlit.app/

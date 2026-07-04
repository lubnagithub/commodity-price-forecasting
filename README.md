# Commodity Price Forecasting Pipeline

An end-to-end Python pipeline that fetches, analyzes, and forecasts gold and
crude oil prices. Built to practice reproducing a time-series econometrics
workflow (stationarity testing, autocorrelation analysis, error-correction
style modeling) in code, and to package it as a small, structured piece of
software rather than a one-off notebook.

## What it does

1. **Fetches data** — pulls daily gold (`GC=F`) and crude oil (`CL=F`) futures
   prices from Yahoo Finance via `yfinance`.
2. **Runs diagnostics** — Augmented Dickey-Fuller (ADF) unit root tests and
   ACF/PACF plots, to check stationarity and autocorrelation structure before
   modeling (the same logic as a Stata `dfuller` + correlogram workflow).
3. **Trains a model** — builds lagged-price features and trains a linear
   regression model to predict the next day's closing price, using a
   **time-based** train/test split (not random — shuffling time series data
   leaks future information into training).
4. **Evaluates & visualizes** — reports RMSE / MAE / R² and plots actual vs.
   predicted prices.
5. **(Optional) Serves predictions via API** — a small Flask endpoint
   (`app.py`) that returns the next predicted price for a given commodity.

## Project structure

```
commodity-forecast/
├── data_loader.py      # Fetches and caches raw price data
├── features.py         # Stationarity tests, ACF/PACF, lag feature engineering
├── model.py             # Train/test split, regression training, evaluation
├── main.py               # Runs the full pipeline end to end
├── app.py                 # Optional Flask API to serve predictions
├── requirements.txt
├── data/                    # Cached CSVs (created on first run)
├── models/                # Saved trained models (created on first run)
└── results/                # Output plots (created on first run)
```

## Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run the full pipeline (fetch data → diagnostics → train → plot):

```bash
python main.py
```

This will populate `data/`, `models/`, and `results/` with cached data,
trained models, and plots for both gold and crude oil.

Optionally, serve predictions via API:

```bash
python app.py
# in another terminal:
curl "http://127.0.0.1:5000/predict?commodity=gold"
```

## Background

This builds on earlier coursework where I ran the same type of analysis in
Stata (ADF/unit root tests, ACF/PACF, error correction models) on gold and
crude oil price data, and separately used Stata for correlation analysis on
an event-management dataset. This project reimplements that statistical
workflow in Python and extends it into a runnable, structured pipeline —
partly to practice writing modular, reusable code rather than analysis
scripts, and partly to explore serving a model's output via an API.

## Possible extensions

- Swap linear regression for an ARIMA/ECM model (`statsmodels` supports both)
  to more directly mirror the original Stata ECM approach
- Add unit tests (`pytest`) for the feature engineering functions
- Containerize with Docker
- Deploy the API publicly (Render/Railway free tier)

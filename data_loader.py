"""
data_loader.py

Handles fetching and caching raw price data for gold and crude oil.
Keeping this separate from analysis/modeling code means we can swap
the data source later (e.g. a different API) without touching anything else.
"""

import os
import pandas as pd
import yfinance as yf

# Yahoo Finance tickers:
#   GC=F  -> Gold futures
#   CL=F  -> WTI Crude Oil futures
TICKERS = {
    "gold": "GC=F",
    "crude_oil": "CL=F",
}

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def fetch_price_history(ticker: str, start: str = "2015-01-01", end: str | None = None) -> pd.DataFrame:
    """
    Download historical daily price data for a single ticker.

    Args:
        ticker: Yahoo Finance ticker symbol (e.g. "GC=F").
        start: Start date as "YYYY-MM-DD".
        end: End date as "YYYY-MM-DD". Defaults to today if None.

    Returns:
        DataFrame indexed by Date with columns: Open, High, Low, Close, Volume.
    """
    df = yf.download(ticker, start=start, end=end, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'. Check the symbol or date range.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Close"]].rename(columns={"Close": "close"})
    df.index.name = "date"
    return df


def load_all(start: str = "2015-01-01", end: str | None = None, save_csv: bool = True) -> dict[str, pd.DataFrame]:
    """
    Fetch price history for every commodity in TICKERS.

    Returns:
        dict mapping commodity name -> DataFrame of prices.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    result = {}
    for name, ticker in TICKERS.items():
        df = fetch_price_history(ticker, start=start, end=end)
        if save_csv:
            path = os.path.join(DATA_DIR, f"{name}.csv")
            df.to_csv(path)
            print(f"Saved {name} data -> {path} ({len(df)} rows)")
        result[name] = df
    return result


if __name__ == "__main__":
    # Quick manual test: run `python data_loader.py` to fetch and cache data.
    data = load_all()
    for name, df in data.items():
        print(f"\n{name.upper()} (last 5 rows):")
        print(df.tail())

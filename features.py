"""
features.py

Time-series diagnostics (stationarity + autocorrelation) and feature
engineering (lag features) used before modeling.

This is the Python equivalent of the ADF / ACF / PACF workflow done
in Stata: same statistical logic, just reproducible in code.
"""

import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import matplotlib.pyplot as plt


def run_adf_test(series: pd.Series, name: str = "series") -> dict:
    """
    Augmented Dickey-Fuller unit root test.

    Returns a dict with the test statistic, p-value, and a plain-English
    verdict on whether the series is stationary at the 5% level.
    """
    result = adfuller(series.dropna())
    verdict = "stationary" if result[1] < 0.05 else "non-stationary"
    print(f"[ADF] {name}: statistic={result[0]:.4f}, p-value={result[1]:.4f} -> {verdict}")
    return {
        "name": name,
        "adf_statistic": result[0],
        "p_value": result[1],
        "is_stationary": bool(result[1] < 0.05),
    }


def plot_acf_pacf(series: pd.Series, name: str = "series", lags: int = 30, save_path: str | None = None):
    """
    Plot ACF and PACF side by side for a given series.
    Saves to file if save_path is provided, otherwise shows interactively.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(series.dropna(), lags=lags, ax=axes[0])
    axes[0].set_title(f"ACF — {name}")
    plot_pacf(series.dropna(), lags=lags, ax=axes[1])
    axes[1].set_title(f"PACF — {name}")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=120)
        print(f"Saved ACF/PACF plot -> {save_path}")
    else:
        plt.show()
    plt.close(fig)


def add_lag_features(df: pd.DataFrame, column: str = "close", lags: tuple[int, ...] = (1, 2, 3, 5)) -> pd.DataFrame:
    """
    Add lagged price columns as predictive features, e.g. close_lag1, close_lag2.
    This is what turns raw price history into a supervised-learning table.
    """
    out = df.copy()
    for lag in lags:
        out[f"{column}_lag{lag}"] = out[column].shift(lag)
    out = out.dropna()
    return out


if __name__ == "__main__":
    # Quick manual check using cached data from data_loader.py
    import os
    gold = pd.read_csv(os.path.join("data", "gold.csv"), index_col="date", parse_dates=True)

    run_adf_test(gold["close"], name="gold (levels)")
    run_adf_test(gold["close"].diff(), name="gold (first difference)")

    plot_acf_pacf(gold["close"], name="gold", save_path=os.path.join("data", "gold_acf_pacf.png"))

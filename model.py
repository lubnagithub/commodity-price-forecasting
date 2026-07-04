"""
model.py

Trains and evaluates a regression model to predict next-day commodity price
from lagged features. Uses a time-based (not random) train/test split,
since shuffling time series data leaks future information into training.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from statsmodels.tsa.arima.model import ARIMA

from features import add_lag_features

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")


def time_based_split(df: pd.DataFrame, test_size: float = 0.2):
    """
    Split a time-ordered DataFrame into train/test sets by date,
    NOT randomly — the last `test_size` fraction becomes the test set.
    """
    split_idx = int(len(df) * (1 - test_size))
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]
    return train, test


def train_and_evaluate(df: pd.DataFrame, target_col: str = "close", name: str = "series") -> dict:
    """
    Build lag features, split by time, train a linear regression model
    to predict the next day's price, and report evaluation metrics.
    """
    feat_df = add_lag_features(df, column=target_col)
    feature_cols = [c for c in feat_df.columns if c.startswith(f"{target_col}_lag")]

    train, test = time_based_split(feat_df)

    X_train, y_train = train[feature_cols], train[target_col]
    X_test, y_test = test[feature_cols], test[target_col]

    model = LinearRegression()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
        "mae": float(mean_absolute_error(y_test, preds)),
        "r2": float(r2_score(y_test, preds)),
    }

    print(f"[{name}] RMSE={metrics['rmse']:.3f}  MAE={metrics['mae']:.3f}  R2={metrics['r2']:.3f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, f"{name}_model.joblib")
    joblib.dump(model, model_path)
    print(f"Saved model -> {model_path}")

    return {
        "model": model,
        "metrics": metrics,
        "y_test": y_test,
        "preds": preds,
        "feature_cols": feature_cols,
    }


def train_and_evaluate_arima(df: pd.DataFrame, target_col: str = "close", name: str = "series",
                              order: tuple[int, int, int] = (1, 1, 1)) -> dict:
    """
    Fit an ARIMA model on the raw (non-lagged) price series and evaluate it
    on the same time-based test split used for the regression model, so the
    two approaches are directly comparable.

    ARIMA is the more "proper" tool for a single time series like this — it
    models the series' own autocorrelation structure directly (the same idea
    behind the ACF/PACF diagnostics and the ECM approach done in Stata),
    rather than treating lagged prices as generic regression features.
    """
    train, test = time_based_split(df[[target_col]])

    model = ARIMA(train[target_col], order=order)
    fitted = model.fit()

    preds = fitted.forecast(steps=len(test))

    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(test[target_col], preds))),
        "mae": float(mean_absolute_error(test[target_col], preds)),
        "r2": float(r2_score(test[target_col], preds)),
    }

    print(f"[{name} - ARIMA{order}] RMSE={metrics['rmse']:.3f}  MAE={metrics['mae']:.3f}  R2={metrics['r2']:.3f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, f"{name}_arima_model.joblib")
    joblib.dump(fitted, model_path)
    print(f"Saved ARIMA model -> {model_path}")

    return {
        "model": fitted,
        "metrics": metrics,
        "y_test": test[target_col],
        "preds": preds,
    }


def compare_models(df: pd.DataFrame, name: str = "series") -> None:
    """
    Train both the linear regression (lag-feature) model and an ARIMA model
    on the same data, and print a side-by-side comparison of RMSE.
    """
    reg_result = train_and_evaluate(df, name=name)
    arima_result = train_and_evaluate_arima(df, name=name)

    print(f"\n--- {name.upper()} model comparison ---")
    print(f"Linear Regression RMSE: {reg_result['metrics']['rmse']:.3f}")
    print(f"ARIMA RMSE:              {arima_result['metrics']['rmse']:.3f}")
    better = "Linear Regression" if reg_result["metrics"]["rmse"] < arima_result["metrics"]["rmse"] else "ARIMA"
    print(f"Lower error: {better}")


if __name__ == "__main__":
    gold = pd.read_csv(os.path.join("data", "gold.csv"), index_col="date", parse_dates=True)
    compare_models(gold, name="gold")

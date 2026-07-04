"""
main.py

Runs the full pipeline end to end:
    1. Fetch gold & crude oil price data
    2. Run stationarity + autocorrelation diagnostics
    3. Train a regression model with a time-based train/test split
    4. Plot actual vs. predicted prices

Usage:
    python main.py
"""

import os
import matplotlib.pyplot as plt

from data_loader import load_all
from features import run_adf_test, plot_acf_pacf
from model import train_and_evaluate, compare_models

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def plot_predictions(y_test, preds, name: str, save_path: str):
    plt.figure(figsize=(10, 4))
    plt.plot(y_test.index, y_test.values, label="Actual")
    plt.plot(y_test.index, preds, label="Predicted")
    plt.title(f"{name.title()} — Actual vs. Predicted Price")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"Saved prediction plot -> {save_path}")


def run_pipeline():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=== Step 1: Fetching data ===")
    data = load_all()

    for name, df in data.items():
        print(f"\n=== Step 2: Diagnostics — {name} ===")
        run_adf_test(df["close"], name=f"{name} (levels)")
        run_adf_test(df["close"].diff(), name=f"{name} (first difference)")
        plot_acf_pacf(df["close"], name=name, save_path=os.path.join(RESULTS_DIR, f"{name}_acf_pacf.png"))

        print(f"\n=== Step 3: Modeling — {name} ===")
        result = train_and_evaluate(df, name=name)
        compare_models(df, name=name)

        print(f"\n=== Step 4: Plotting predictions — {name} ===")
        plot_predictions(
            result["y_test"], result["preds"], name,
            save_path=os.path.join(RESULTS_DIR, f"{name}_predictions.png")
        )

    print("\nPipeline complete. See the 'results/' folder for plots and 'models/' for saved models.")


if __name__ == "__main__":
    run_pipeline()

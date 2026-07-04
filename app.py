"""
app.py

Small Flask API that serves predictions from a trained model.
This is the "stretch goal" piece: it turns the project from
"a script that produces plots" into "a service that answers requests" —
the difference between analysis and software.

Run locally with:
    python app.py
Then in another terminal:
    curl "http://127.0.0.1:5000/predict?commodity=gold"
"""

import os
import joblib
import pandas as pd
from flask import Flask, request, jsonify

from features import add_lag_features

app = Flask(__name__)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def load_latest_features(commodity: str) -> pd.DataFrame:
    """Load cached price data and build the most recent row of lag features."""
    csv_path = os.path.join(DATA_DIR, f"{commodity}.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"No cached data for '{commodity}'. Run data_loader.py first.")

    df = pd.read_csv(csv_path, index_col="date", parse_dates=True)
    feat_df = add_lag_features(df, column="close")
    return feat_df.iloc[[-1]]  # most recent row, as a DataFrame


@app.route("/predict", methods=["GET"])
def predict():
    commodity = request.args.get("commodity", "gold").lower()
    model_path = os.path.join(MODEL_DIR, f"{commodity}_model.joblib")

    if not os.path.exists(model_path):
        return jsonify({"error": f"No trained model found for '{commodity}'. Run model.py first."}), 404

    model = joblib.load(model_path)
    latest_row = load_latest_features(commodity)
    feature_cols = [c for c in latest_row.columns if c.startswith("close_lag")]

    prediction = model.predict(latest_row[feature_cols])[0]

    return jsonify({
        "commodity": commodity,
        "as_of_date": str(latest_row.index[0].date()),
        "predicted_next_close": round(float(prediction), 2),
    })


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Commodity price forecast API",
        "usage": "/predict?commodity=gold or /predict?commodity=crude_oil",
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)

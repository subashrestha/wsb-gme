"""Evaluate a saved model on the most recent holdout slice and print metrics."""
import argparse
import pandas as pd
from pathlib import Path
import joblib
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from config import FEATURES_CSV, MODEL_PATH

def main(features_csv: str, model_path: str):
    df = pd.read_csv(features_csv or FEATURES_CSV).dropna()
    bundle = joblib.load(model_path or MODEL_PATH)
    model = bundle["model"]
    feature_cols = bundle["features"]
    X = df[feature_cols].values
    y = df["target_up_next_3d"].values
    # Use last 20% as holdout
    split = int(len(df)*0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    y_prob = model.predict_proba(X_test)[:,1]
    y_pred = (y_prob >= 0.5).astype(int)
    print("ROC-AUC:", roc_auc_score(y_test, y_prob))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred, digits=3))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_csv", type=str, default=str(FEATURES_CSV))
    ap.add_argument("--model_path", type=str, default=str(MODEL_PATH))
    args = ap.parse_args()
    main(args.features_csv, args.model_path)

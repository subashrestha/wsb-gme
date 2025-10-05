"""Train a RandomForest model to predict 3-day-ahead movement from Reddit features."""
import argparse
import pandas as pd
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import joblib
from config import FEATURES_CSV, MODEL_PATH, RANDOM_STATE

def select_features(df: pd.DataFrame):
    exclude = {"date","close","return_1d","return_3d","target_up_next_day","target_up_next_3d"}
    num_cols = [c for c in df.columns if c not in exclude and df[c].dtype != 'O']
    return num_cols

def main(features_csv: str, model_out: str):
    df = pd.read_csv(features_csv or FEATURES_CSV)
    df = df.dropna().reset_index(drop=True)
    feature_cols = select_features(df)
    X = df[feature_cols].values
    y = df["target_up_next_3d"].values
    # Time series CV for a realistic split
    tscv = TimeSeriesSplit(n_splits=5)
    aucs = []
    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)
        y_prob = clf.predict_proba(X_test)[:,1]
        aucs.append(roc_auc_score(y_test, y_prob))
    final_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )
    final_model.fit(X, y)
    out_path = Path(model_out or MODEL_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final_model, "features": feature_cols}, out_path)
    print(f"Saved model to {out_path} | CV ROC-AUC: {sum(aucs)/len(aucs):.3f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_csv", type=str, default=str(FEATURES_CSV))
    ap.add_argument("--model_out", type=str, default=str(MODEL_PATH))
    args = ap.parse_args()
    main(args.features_csv, args.model_out)

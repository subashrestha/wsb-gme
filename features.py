"""Feature assembly: join aggregated Reddit, sentiment, and price to build modeling table."""
import argparse
import pandas as pd
from pathlib import Path
from config import (INTERIM_DIR, PROCESSED_DIR, REDDIT_DAILY_CSV, MERGED_DAILY_CSV, FEATURES_CSV)

def main(reddit_daily_path: str, merged_path: str):
    daily = pd.read_csv(reddit_daily_path or REDDIT_DAILY_CSV)
    merged = pd.read_csv(merged_path or MERGED_DAILY_CSV)
    # Left-join optional sentiment if present
    sent_path = INTERIM_DIR / "reddit_daily_sentiment.csv"
    if sent_path.exists():
        sent = pd.read_csv(sent_path)
        merged = pd.merge(merged, sent, on="date", how="left")
        sentiment_cols = ["sent_compound", "sent_pos", "sent_neg"]
        for col in sentiment_cols:
            if col in merged.columns:
                merged[col] = merged[col].fillna(0.0)
    # Lag reddit features to avoid leakage
    for c in [c for c in daily.columns if c not in ["date"]]:
        merged[f"lag1_{c}"] = merged[c].shift(1) if c in merged.columns else None
    # Drop rows with missing target
    merged = merged.dropna(subset=["target_up_next_3d"]).reset_index(drop=True)
    merged.to_csv(FEATURES_CSV, index=False)
    print(f"Wrote: {FEATURES_CSV}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reddit_daily_path", type=str, default=str(REDDIT_DAILY_CSV))
    ap.add_argument("--merged_path", type=str, default=str(MERGED_DAILY_CSV))
    args = ap.parse_args()
    main(args.reddit_daily_path, args.merged_path)

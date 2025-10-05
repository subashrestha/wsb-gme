"""ETL: Load raw CSVs, filter Reddit posts for GME, aggregate daily, and merge with GME prices."""
import argparse
import pandas as pd
from pathlib import Path
from config import (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, KEYWORDS, REDDIT_CSV, GME_CSV,
                    REDDIT_TIME_COL, STOCK_DATE_COL, REDDIT_DAILY_CSV, MERGED_DAILY_CSV)
from utils import contains_keywords, try_parse_datetime, normalize_text

def load_reddit(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    # Attempt to locate text columns
    text_cols = [c for c in df.columns if c.lower() in ["title","selftext","body","text"]]
    if not text_cols:
        # Fallback: use all object columns concatenated
        obj_cols = df.select_dtypes(include='object').columns.tolist()
        text_cols = obj_cols[:1] if obj_cols else []
    time_col = None
    for cand in [REDDIT_TIME_COL, "created", "created_at", "created_utc"]:
        if cand in df.columns:
            time_col = cand; break
    if time_col is None:
        raise ValueError("Could not find a timestamp column in Reddit CSV.")
    # Build a 'text' field
    df["__text__"] = df[text_cols].astype(str).agg(" ".join, axis=1) if text_cols else ""
    # Basic fields with safe defaults
    for col in ["score","num_comments","total_awards_received","ups","downs"]:
        if col not in df.columns:
            df[col] = 0
    # Parse timestamp to date (UTC) and floor to day
    ts = try_parse_datetime(df[time_col])
    df["date"] = ts.dt.tz_convert(None).dt.date if ts.dt.tz is not None else ts.dt.date
    # Filter to GME-related posts
    mask = df["__text__"].apply(lambda x: contains_keywords(x, KEYWORDS))
    df = df.loc[mask].copy()
    return df

def aggregate_reddit_daily(df: pd.DataFrame) -> pd.DataFrame:
    grp = (df.groupby("date", as_index=False)
             .agg(posts=("__text__", "size"),
                  comments=("num_comments","sum"),
                  score=("score","sum"),
                  awards=("total_awards_received","sum")))
    # Daily deltas
    grp = grp.sort_values("date")
    for c in ["posts","comments","score","awards"]:
        grp[f"delta_{c}"] = grp[c].diff()
    return grp

def load_gme_prices(path: Path) -> pd.DataFrame:
    prices = pd.read_csv(path)
    if STOCK_DATE_COL not in prices.columns:
        # Try common alternatives
        for c in ["date","Date","DATE"]:
            if c in prices.columns:
                prices.rename(columns={c: STOCK_DATE_COL}, inplace=True)
                break
    prices[STOCK_DATE_COL] = pd.to_datetime(prices[STOCK_DATE_COL], errors='coerce').dt.date
    # Prefer Adj Close if present
    price_col = "Adj Close" if "Adj Close" in prices.columns else "Close"
    prices = prices[[STOCK_DATE_COL, price_col]].rename(columns={price_col: "close"})
    return prices

def merge_daily(reddit_daily: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    merged = pd.merge(reddit_daily, prices, left_on="date", right_on=STOCK_DATE_COL, how="inner")
    merged = merged.drop(columns=[STOCK_DATE_COL])
    merged = merged.sort_values("date")
    # Future movement targets
    merged["return_1d"] = merged["close"].pct_change().shift(-1)
    merged["target_up_next_day"] = (merged["return_1d"] > 0).astype(int)

    future_close_3d = merged["close"].shift(-3)
    merged["return_3d"] = (future_close_3d - merged["close"]) / merged["close"]
    merged["target_up_next_3d"] = (merged["return_3d"] > 0).astype(int)
    return merged

def main(reddit_csv: str, gme_csv: str):
    reddit_path = Path(reddit_csv) if reddit_csv else REDDIT_CSV
    gme_path = Path(gme_csv) if gme_csv else GME_CSV

    reddit = load_reddit(reddit_path)
    daily = aggregate_reddit_daily(reddit)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_csv(REDDIT_DAILY_CSV, index=False)

    prices = load_gme_prices(gme_path)
    merged = merge_daily(daily, prices)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_csv(MERGED_DAILY_CSV, index=False)
    print(f"Wrote: {REDDIT_DAILY_CSV}\nWrote: {MERGED_DAILY_CSV}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reddit_csv", type=str, default=str(REDDIT_CSV), help="Path to reddit CSV")
    ap.add_argument("--gme_csv", type=str, default=str(GME_CSV), help="Path to GME prices CSV")
    args = ap.parse_args()
    main(args.reddit_csv, args.gme_csv)

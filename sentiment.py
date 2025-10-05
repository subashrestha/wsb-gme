"""Compute daily sentiment features for Reddit posts using VADER (NLTK)."""
import argparse
import pandas as pd
from pathlib import Path
from config import RAW_DIR, INTERIM_DIR, PROCESSED_DIR, REDDIT_CSV, REDDIT_DAILY_CSV
from utils import try_parse_datetime
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk

def ensure_vader():
    try:
        _ = SentimentIntensityAnalyzer()
    except Exception:
        nltk.download('vader_lexicon')
    return SentimentIntensityAnalyzer()

def compute_post_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    sia = ensure_vader()
    # Build text column
    text_cols = [c for c in df.columns if c.lower() in ["title","selftext","body","text"]]
    if not text_cols:
        text_cols = df.select_dtypes(include='object').columns.tolist()[:1]
    df["__text__"] = df[text_cols].astype(str).agg(" ".join, axis=1) if text_cols else ""
    s = df["__text__"].fillna("").astype(str).map(sia.polarity_scores)
    s_df = pd.DataFrame(list(s)).add_prefix("sent_")
    out = pd.concat([df.reset_index(drop=True), s_df], axis=1)
    return out

def daily_sentiment(df: pd.DataFrame, time_col: str = "created_utc") -> pd.DataFrame:
    ts = try_parse_datetime(df[time_col])
    df["date"] = ts.dt.tz_convert(None).dt.date if ts.dt.tz is not None else ts.dt.date
    grp = (df.groupby("date", as_index=False)
           .agg(sent_pos=("sent_pos","mean"),
                sent_neg=("sent_neg","mean"),
                sent_neu=("sent_neu","mean"),
                sent_compound=("sent_compound","mean")))
    return grp

def main(reddit_csv: str):
    path = Path(reddit_csv) if reddit_csv else REDDIT_CSV
    df = pd.read_csv(path, low_memory=False)
    if "created_utc" not in df.columns:
        # attempt other names
        for c in ["created","created_at","timestamp","time"]:
            if c in df.columns:
                df.rename(columns={c:"created_utc"}, inplace=True)
                break
    posts_scored = compute_post_sentiment(df)
    daily = daily_sentiment(posts_scored, time_col="created_utc")
    out_path = INTERIM_DIR / "reddit_daily_sentiment.csv"
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out_path, index=False)
    print(f"Wrote: {out_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reddit_csv", type=str, default=str(REDDIT_CSV), help="Path to reddit CSV")
    args = ap.parse_args()
    main(args.reddit_csv)

"""Simple EDA summaries printed to stdout."""
import argparse
import pandas as pd
from config import RAW_DIR, REDDIT_CSV, GME_CSV

def main(reddit_csv: str, gme_csv: str):
    r = pd.read_csv(reddit_csv or REDDIT_CSV, low_memory=False)
    g = pd.read_csv(gme_csv or GME_CSV)
    print("Reddit shape:", r.shape)
    print("Reddit columns:", list(r.columns))
    print(r.sample(min(5, len(r))).T)
    print("\nGME shape:", g.shape)
    print("GME columns:", list(g.columns))
    print(g.head().T)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reddit_csv", type=str, default=str(REDDIT_CSV))
    ap.add_argument("--gme_csv", type=str, default=str(GME_CSV))
    args = ap.parse_args()
    main(args.reddit_csv, args.gme_csv)

# Reddit WSB → GME Movement (Python)

A from-scratch Python port of an R project that studies whether daily Reddit r/wallstreetbets activity
relates to next-day price movement of GameStop (GME).

## Repo Layout
```
wsb-gme-python/
├─ config.py
├─ utils.py
├─ etl.py                 # filter posts for GME, aggregate daily, merge with prices
├─ sentiment.py           # optional: compute daily VADER sentiment
├─ features.py            # assemble modeling table with lags and (optional) sentiment
├─ train.py               # train logistic regression (time-series CV)
├─ evaluate.py            # holdout evaluation & metrics
├─ data/
│  ├─ raw/                # put reddit_wsb.csv, GME_daily.csv here
│  ├─ interim/            # generated daily aggregates & sentiment
│  └─ processed/          # merged_daily.csv, features.csv
├─ models/                # saved model .pkl
└─ requirements.txt
```

## Quickstart
1. **Install deps**
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   python -c "import nltk; nltk.download('vader_lexicon')"  # for sentiment
   ```

2. **Place data**
   Put `reddit_wsb.csv` and `GME_daily.csv` in `data/raw/` (already copied if you used this bundle).

3. **Run pipeline**
   ```bash
   python etl.py
   python sentiment.py              # optional, adds daily sentiment
   python features.py
   python train.py
   python evaluate.py
   ```

## Notes
- The ETL script tries common Reddit column names and timestamp formats.
- Target is `target_up_next_day`, defined from next-day price change of `close`.
- Features include counts (`posts`, `comments`, `score`, `awards`) and their day-over-day deltas; lags are used to avoid leakage.
- Add more robust NLP features later (TF-IDF, transformer embeddings) by extending `features.py`.

## Repro
This bundle includes placeholder-safe code paths. If your CSVs differ, pass custom paths:
```bash
python etl.py --reddit_csv data/raw/reddit_wsb.csv --gme_csv data/raw/GME_daily.csv
```

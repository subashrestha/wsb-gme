"""Project configuration variables."""
from pathlib import Path

# Root paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# Filenames (override via CLI if needed)
REDDIT_CSV = RAW_DIR / "reddit_wsb.csv"
GME_CSV = RAW_DIR / "GME_daily.csv"

# Date column names (autodetected if None)
REDDIT_TIME_COL = "created_utc"  # will fallback to 'created', 'created_at' if missing
STOCK_DATE_COL = "Date"

# Symbols/keywords to match for GME posts
KEYWORDS = ["gme", "game stop", "gamestop", "gme?", "gme!"]

# Output files
REDDIT_DAILY_CSV = INTERIM_DIR / "reddit_daily.csv"
MERGED_DAILY_CSV = PROCESSED_DIR / "merged_daily.csv"
FEATURES_CSV = PROCESSED_DIR / "features.csv"
MODEL_PATH = MODELS_DIR / "rf_gme.pkl"

# Random seed
RANDOM_STATE = 42

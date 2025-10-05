import re
import pandas as pd

def normalize_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    return re.sub(r"\s+", " ", s.lower()).strip()

def contains_keywords(text, keywords):
    t = normalize_text(text)
    return any(k in t for k in keywords)

def try_parse_datetime(series, utc=True):
    # Attempt to parse multiple common formats or epoch seconds
    s = series.copy()
    # If numeric, treat as epoch seconds
    if pd.api.types.is_numeric_dtype(s):
        dt = pd.to_datetime(s, unit='s', utc=True, errors='coerce')
    else:
        dt = pd.to_datetime(s, utc=True, errors='coerce')
    if not utc:
        return dt.tz_localize(None)
    return dt

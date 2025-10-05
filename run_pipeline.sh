#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 1. Create (or reuse) the virtual environment and activate it.
python3 -m venv "$REPO_ROOT/.venv"
source "$REPO_ROOT/.venv/bin/activate"

# 2. Install dependencies and ensure the VADER lexicon is available.
pip install --upgrade pip
pip install -r "$REPO_ROOT/requirements.txt"
python - <<'PY'
import nltk
try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')
PY

# 3. Run the project pipeline end-to-end.
python "$REPO_ROOT/etl.py"
python "$REPO_ROOT/sentiment.py"
python "$REPO_ROOT/features.py"
python "$REPO_ROOT/train.py"
python "$REPO_ROOT/evaluate.py"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
    python3.12 -m venv .venv
fi
if [[ ! -f .venv/cardiolens-ready.txt ]]; then
    .venv/bin/python -m pip install -r requirements.txt
    touch .venv/cardiolens-ready.txt
fi
exec .venv/bin/python -m streamlit run app.py "$@"

#!/usr/bin/env bash
  set -euo pipefail
  
  cd "$(dirname "$0")/../bayesian"

  python3 -m venv .venv
  .venv/bin/pip install -q -r requirements.txt
  
  if [ -f "$SUPERSET_ROOT_PATH/bayesian/.env" ] && [ ! -f .env ]; then
    cp "$SUPERSET_ROOT_PATH/bayesian/.env" .env
  fi

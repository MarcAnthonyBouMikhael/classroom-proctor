#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3.12 -m venv .venv
fi
if [ ! -f .venv/classroom-proctor-2.0.1 ]; then
  .venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
  touch .venv/classroom-proctor-2.0.1
fi
exec .venv/bin/python run.py "$@"

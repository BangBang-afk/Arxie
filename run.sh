#!/usr/bin/env sh
# Start Arxie from anywhere; extra arguments go to start.py.
cd "$(dirname "$0")" || exit 1
if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3.10 or newer is required. Install it from https://www.python.org/downloads/"
  exit 1
fi
exec python3 start.py "$@"

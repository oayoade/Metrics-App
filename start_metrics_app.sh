#!/bin/zsh

set -euo pipefail

script_dir=${0:A:h}
cd "$script_dir"

python_bin="python3"
if [[ -x ".venv/bin/python" ]]; then
  python_bin=".venv/bin/python"
fi

csv_path="${1:-${METRICS_CSV_PATH:-}}"

if [[ -z "$csv_path" ]]; then
  csv_path=$(find . -maxdepth 3 -type f -name '*.csv' ! -path './.venv/*' -print | sort | tail -n 1)
fi

if [[ -z "$csv_path" ]]; then
  echo "No metrics CSV found. Set METRICS_CSV_PATH or place a .csv file in the workspace." >&2
  exit 1
fi

exec "$python_bin" support_health.py "$csv_path"

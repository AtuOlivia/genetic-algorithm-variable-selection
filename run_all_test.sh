#!/usr/bin/env bash
set -euo pipefail

echo "=== Current directory ==="
pwd
echo

export PYTHONPATH="$(pwd)"

echo "=== Python version ==="
python --version
echo

echo "=== 1) Running pytest ==="
python -m pytest -q
echo

echo "=== 2) Running assess.py (diabetes demo) ==="
if [[ -f "tests/assess.py" ]]; then
  python tests/assess.py
elif [[ -f "GA/tests/assess.py" ]]; then
  python GA/tests/assess.py
else
  echo "ERROR: assess.py not found in tests/assess.py or GA/tests/assess.py"
  exit 1
fi
echo

echo "=== 3) Running baseball_test.py ==="
if [[ -f "baseball_test.py" ]]; then
  python baseball_test.py
else
  echo "ERROR: baseball_test.py not found at project root."
  echo "Please save your baseball demo script as ./baseball_test.py"
  exit 1
fi

echo
echo "=== All done! ==="
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/.venv/bin:$PATH"
ruff check app frontend tests
ruff format --check app frontend tests
mypy app frontend
pytest -q

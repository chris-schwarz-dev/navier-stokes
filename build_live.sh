#!/usr/bin/env bash
# Builds the live viewer (kept for old instructions; the Makefile does the work now).
# Equivalent to: make live
set -euo pipefail
cd "$(dirname "$0")"
make live
echo "done: run with ./simulation (from the repo root: it loads data/tum_logo_array.txt relative to the working directory)"

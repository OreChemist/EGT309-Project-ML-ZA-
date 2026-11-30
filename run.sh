#!/usr/bin/env bash
# run.sh - one command to run the whole pipeline.
# Usage (from the repo root):  bash run.sh

set -euo pipefail                       # stop at the first error, and on unset variables

cd "$(dirname "$0")"                    # always run from the repo root, wherever this is called from

python src/main.py "$@"                 # run the pipeline; extra options (e.g. --config x.yaml) pass through
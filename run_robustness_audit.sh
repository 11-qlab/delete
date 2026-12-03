#!/usr/bin/env bash
set -euo pipefail

# Reproduces the four robustness runs from the 2026-12-03 audit log
# and saves individual logs + combined log under ./robustness_runs/.

OUTDIR_BASE="robustness_runs"
mkdir -p "$OUTDIR_BASE"

run_case () {
    local tag="$1"
    shift
    echo "################ ARGS: $*" | tee "$OUTDIR_BASE/${tag}.log"
    python3 nme_audit.py "$@" --outdir "$OUTDIR_BASE/out_${tag}" | tee -a "$OUTDIR_BASE/${tag}.log"
}

run_case "equal_s020"
run_case "equal_s010" --sigma 0.1
run_case "emp_s020"   --weights empirical
run_case "emp_s010"   --weights empirical --sigma 0.1

cat "$OUTDIR_BASE"/equal_s020.log     "$OUTDIR_BASE"/equal_s010.log     "$OUTDIR_BASE"/emp_s020.log     "$OUTDIR_BASE"/emp_s010.log > "$OUTDIR_BASE/combined_robustness_audit.log"

echo "Wrote combined log to $OUTDIR_BASE/combined_robustness_audit.log"

#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# Run all 4 ATO section crawlers in parallel, then merge their outputs.
#
# Usage:  ./run_all.sh
#
# Each crawler:
#   - writes its discovered URLs to ato_links_<section>.txt (incremental)
#   - logs its console output to logs/<section>.log
#
# When all 4 finish, merge_links.py combines them into ato_links.txt.
# -----------------------------------------------------------------------------

set -u  # treat unset vars as errors (but NOT -e — we want to merge even if a crawler fails)

# Run from the script's own directory so relative paths Just Work
cd "$(dirname "$0")"

# Pick a Python interpreter: prefer the local venv if it exists
if [[ -x "venv/bin/python" ]]; then
    PY="venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PY="python3"
else
    PY="python"
fi
echo "Using Python: $($PY --version 2>&1) ($PY)"

mkdir -p logs

START_TS=$(date +%s)
echo "=============================================================="
echo " ATO recursive crawl — 4 sections in parallel"
echo " Started: $(date)"
echo "=============================================================="

# Launch all 4 in the background. Each writes its own per-section file
# and streams its log to logs/<section>.log.
$PY crawl_tax_return.py        > logs/your_tax_return.log         2>&1 &
PID1=$!
$PY crawl_income_deductions.py > logs/income_deductions.log       2>&1 &
PID2=$!
$PY crawl_medicare.py          > logs/medicare.log                2>&1 &
PID3=$!
$PY crawl_jobs_employment.py   > logs/jobs_employment.log         2>&1 &
PID4=$!

echo "Launched:"
echo "  PID $PID1  Your Tax Return                       -> logs/your_tax_return.log"
echo "  PID $PID2  Income Deductions Offsets And Records -> logs/income_deductions.log"
echo "  PID $PID3  Medicare And Private Health Insurance -> logs/medicare.log"
echo "  PID $PID4  Jobs And Employment Types             -> logs/jobs_employment.log"
echo ""
echo "Tip: tail -f logs/*.log   (in another terminal) to watch progress."
echo ""

# If the user Ctrl-Cs the launcher, kill the children too.
trap 'echo; echo "Interrupted — killing crawlers..."; kill $PID1 $PID2 $PID3 $PID4 2>/dev/null; wait; exit 130' INT TERM

# Wait for each, capture exit codes
FAIL=0
for PID in $PID1 $PID2 $PID3 $PID4; do
    if ! wait "$PID"; then
        echo "  ! Crawler PID $PID exited non-zero"
        FAIL=$((FAIL + 1))
    fi
done

END_TS=$(date +%s)
ELAPSED=$((END_TS - START_TS))

echo ""
echo "=============================================================="
echo " All crawlers finished in ${ELAPSED}s. Failures: $FAIL"
echo "=============================================================="
echo ""
echo "Merging into ato_links.txt..."
$PY merge_links.py

echo ""
echo "Done. Final output: ato_links.txt"

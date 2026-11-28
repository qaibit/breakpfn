#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"

echo "=== [1/2] Verifying Table 1, Series-Clustered DeLong SEs, and Hypothesis Tests ==="
"$PYTHON_BIN" -B scripts/verify_paper_results.py

echo ""
echo "=== [2/2] Regenerating All Manuscript & Presentation Vector Figures (Figures 1-3) ==="
"$PYTHON_BIN" -B scripts/build_figures.py

echo ""
echo "[COMPLETE] All tables, hypothesis tests, and vector figures reproduced cleanly."

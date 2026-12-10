#!/usr/bin/env bash
# Build report/report.pdf from report/report.tex.
#   1. If a LaTeX engine is installed (pdflatex / tectonic / latexmk), use it directly.
#   2. Otherwise (this machine): pandoc converts the LaTeX to standalone HTML (equations as
#      MathML, figures embedded), and headless Google Chrome prints that HTML to PDF.
set -euo pipefail
cd "$(dirname "$0")"
if command -v latexmk >/dev/null; then latexmk -pdf -quiet report.tex; exit; fi
if command -v tectonic >/dev/null; then tectonic report.tex; exit; fi
if command -v pdflatex >/dev/null; then pdflatex -interaction=nonstopmode report.tex && pdflatex -interaction=nonstopmode report.tex; exit; fi

CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
pandoc report.tex --from latex --to html5 --standalone --embed-resources --mathml --number-sections \
  --css style.css --resource-path=.:.. -o report.html
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="$PWD/report.pdf" "file://$PWD/report.html" 2>/dev/null
echo "built $PWD/report.pdf"

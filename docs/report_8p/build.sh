#!/usr/bin/env bash
# Build the 8-page report PDF: cover + body (+ references) via headless Chrome, merged with pypdf.
# Usage: PY=/path/to/python-with-pypdf bash docs/report_8p/build.sh
set -euo pipefail
cd "$(dirname "$0")"
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PY="${PY:-python3}"
OUT="../EventFlow_Final_Report_8pages.pdf"
TMP="$(mktemp -d)"
for f in cover report; do
  "$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --allow-file-access-from-files \
    --print-to-pdf="$TMP/$f.pdf" "file://$PWD/$f.html" 2>/dev/null
done
"$PY" - "$TMP/cover.pdf" "$TMP/report.pdf" "$OUT" <<'EOF'
import sys
from pypdf import PdfWriter, PdfReader
w = PdfWriter()
for p in sys.argv[1:3]:
    w.append(PdfReader(p))
w.add_metadata({"/Title": "EventFlow: Temporal Event Prediction (AI2210 Final Report)", "/Author": "Team BoP"})
w.write(sys.argv[3])
print("cover pages:", len(PdfReader(sys.argv[1]).pages), "| body+refs pages:", len(PdfReader(sys.argv[2]).pages))
EOF
echo "wrote $OUT"

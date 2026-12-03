#!/usr/bin/bash
# report.html -> PDF with headless Chrome, then page previews for checking
cd "$(dirname "$0")"
OUT=LFM3-1.7B-JA-Answer-Boast-report.pdf
"/c/Program Files/Google/Chrome/Application/chrome.exe" --headless=new --disable-gpu --no-pdf-header-footer \
  --allow-file-access-from-files --print-to-pdf="$(cygpath -w "$PWD/$OUT")" "file:///$(cygpath -m "$PWD/report.html")" 2>/dev/null
python -X utf8 - "$OUT" <<'PY'
import sys, pypdfium2 as pdfium
pdf = pdfium.PdfDocument(sys.argv[1])
print("pages", len(pdf))
for i in range(len(pdf)):
    pdf[i].render(scale=1.6).to_pil().save(f"preview-{i+1}.png")
PY

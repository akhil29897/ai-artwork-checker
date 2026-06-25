#!/usr/bin/env bash
# One-time setup: isolated venv + dependencies + pre-downloaded detector model.
# Safe to re-run. Delete the whole thing any time with:  rm -rf .venv
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
echo "▸ Creating virtual environment (.venv)…"
"$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip >/dev/null

echo "▸ Installing core dependencies (Pillow, numpy, Flask)…"
pip install "Pillow>=10.0" "numpy>=1.24" "Flask>=3.0"

echo "▸ Installing C2PA / Content Credentials reader (optional)…"
if pip install "c2pa-python>=0.5"; then
  echo "  ✓ c2pa-python installed."
else
  echo "  ⚠ c2pa-python failed to install — provenance falls back to a raw-bytes scan. Continuing."
fi

echo "▸ Installing neural layer (torch + transformers). This is the big download…"
pip install "torch>=2.2" "transformers>=4.40"

MODELS="${AICHECK_MODEL:-haywoodsloan/ai-image-detector-deploy,Ateeqq/ai-vs-human-image-detector}"
echo "▸ Pre-downloading detector ensemble: $MODELS …"
python - "$MODELS" <<'PY'
import sys
from transformers import pipeline
for m in [x.strip() for x in sys.argv[1].split(",") if x.strip()]:
    print("  -", m, flush=True)
    pipeline("image-classification", model=m)
print("  ✓ models cached.")
PY

echo ""
echo "✓ Setup complete."
echo "  CLI:  ./aicheck.sh path/to/image.png"
echo "  Web:  ./aicheck.sh serve   then open http://127.0.0.1:8000"

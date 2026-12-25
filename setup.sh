#!/bin/sh
# One-time setup: a Python environment in .venv, four packages, and the line-drawing model (17 MB), checked by its sha256.
set -e
cd "$(dirname "$0")"
command -v swift >/dev/null || { echo "swift not found: run  xcode-select --install  first"; exit 1; }

# onnxruntime, which runs the line model, is built for some Python versions only: use the first Python here that it installs on
ok=""
for py in python3.12 python3.13 python3.11 python3.10 python3; do
  command -v "$py" >/dev/null || continue
  rm -rf .venv
  "$py" -m venv .venv 2>/dev/null || continue
  .venv/bin/python -m pip install --quiet --upgrade pip >/dev/null 2>&1 || true
  if .venv/bin/python -m pip install --quiet -r requirements.txt >/dev/null 2>&1; then ok="$py"; break; fi
done
[ -n "$ok" ] || { rm -rf .venv; echo "The Python on this Mac is too old. Get Python 3.12 from https://www.python.org/downloads/macos/ , open the file and click through, open a new Terminal window, type  cd ink-sticker  and run  sh setup.sh  again."; exit 1; }
echo "python ok  $(.venv/bin/python --version 2>&1) ($ok)"

mkdir -p models
MODEL=models/informative-drawings_anime_1024x1024.onnx
WANT=d3988ac6cdc0c606af45859dd362ac5e6cc2e52e55a9d7ec9ee7d05e857719aa
if [ ! -f "$MODEL" ]; then
  curl -L --fail --silent --show-error -o "$MODEL" \
    "https://huggingface.co/x-Liola-x/informative-drawings-onnx/resolve/f6030b3ad1e84c5ebcf1e508a67b8d4ae697ccda/informative-drawings_anime_1024x1024.onnx"
fi
GOT=$(shasum -a 256 "$MODEL" | cut -d' ' -f1)
[ "$GOT" = "$WANT" ] || { echo "model file is not the expected one ($GOT): delete $MODEL and run again"; exit 1; }
echo "model ok   $GOT"
echo "ready: .venv/bin/python manga_sticker.py make example/dog.jpg"

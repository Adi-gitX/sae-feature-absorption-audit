#!/usr/bin/env bash
# Large raw-result JSONs are stored gzip-compressed (GitHub file-size limits). Restore them byte-identically.
set -euo pipefail
cd "$(dirname "$0")/../results"
for f in *.json.gz; do [ -e "$f" ] || continue; [ -e "${f%.gz}" ] || gunzip -k "$f"; done

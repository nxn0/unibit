#!/bin/sh
# Download microsoft/bitnet-b1.58-2B-4T-gguf (I2_S, ~1.19 GB) for `make run-2b`.
set -eu
out="${1:-models/dl/ggml-model-i2_s.gguf}"
url="https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf/resolve/main/ggml-model-i2_s.gguf"
mkdir -p "$(dirname "$out")"
echo "fetching $url"
curl -L --fail --retry 5 -C - -o "$out" "$url"
head -c 4 "$out" | grep -q GGUF || { echo "error: $out is not a GGUF file"; exit 1; }
ls -l "$out"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base=https://huggingface.co/allenai/OLMoE-1B-7B-0924/resolve/6d84c48581ece794365f2b8e9cfb043c68ade9c5
mkdir -p .work/model
cd .work/model
for name in config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors.index.json generation_config.json model-0000{1,2,3}-of-00003.safetensors; do
    if [[ ! -e "$name" ]]; then
        curl -fLSs --retry 4 -C - "$base/$name" -o "$name.part"
        mv "$name.part" "$name"
    fi
done
sha256sum -c ../../data/model.sha256

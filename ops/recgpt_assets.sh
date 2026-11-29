#!/usr/bin/env bash
set -euo pipefail

assets=${1:-artifacts/recgpt/assets}
mkdir -p "$assets/upstream/utils" "$assets/upstream/vae_ckpt" "$assets/mpnet"
upstream=https://raw.githubusercontent.com/HKUDS/RecGPT/cd19656e455f514a94fd1e41f43aa38381d0a90c
mpnet=https://huggingface.co/sentence-transformers/all-mpnet-base-v2/resolve/e8c3b32edf5434bc2275fc9bab85f82640a19130

download() {
    local url=$1 path=$2
    if [[ ! -s "$path" ]]; then
        curl --fail --silent --show-error --location --retry 3 --output "$path.part" "$url"
        mv "$path.part" "$path"
    fi
}

for file in model.py modeling_gpt2_rec.py utils/fsq.py vae_ckpt/vae_len4_fsq88865_ep90.pt; do
    download "$upstream/$file" "$assets/upstream/$file"
done
download https://huggingface.co/hkuds/RecGPT_model/resolve/823da74/recgpt_layer_3_weight.pt \
    "$assets/recgpt_layer_3_weight.pt"
for file in config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt model.safetensors; do
    download "$mpnet/$file" "$assets/mpnet/$file"
done

# Keep the API version used by upstream alongside the project's existing PyTorch.
.venv/bin/python -m pip install --target "$assets/deps" \
    'transformers==4.34.1' 'tokenizers==0.14.1' 'huggingface-hub==0.17.3' \
    'safetensors==0.5.3' 'requests==2.32.5' 'numpy>=1.26,<3'

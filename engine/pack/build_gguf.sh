#!/usr/bin/env bash
# Makes the speech model as one GGUF file, from Cohere's official model.
#
#   engine/pack/build_gguf.sh [OUT]      default ~/.cache/rubiyomi-live-subs/model
#
# Needs gcc, curl and Python with numpy, torch, safetensors and transformers (PYTHON=... picks one).
# ORIGINAL=folder uses a copy of Cohere's model already downloaded; it is checked too.
set -euo pipefail
cd "$(dirname "$0")"
py=${PYTHON:-python3}
cache=$HOME/.cache/rubiyomi-live-subs/upstream
original=${ORIGINAL:-$cache/cohere-transcribe-2.0-nano}
out=${1:-$HOME/.cache/rubiyomi-live-subs/model}
gguf=$out/cohere-transcribe-2.0-nano-Q4_1.gguf
expected=21bb8faeef9c7b86dedd3e79a4969bd9277ce82561a3cf62849e924e14d19523
hf=https://huggingface.co
cohere=$hf/CohereLabs/cohere-transcribe-2.0-nano/resolve/d99838e261282b5198596c33d7a106ca66230ff0
mkdir -p "$cache" "$out"

# 1. Cohere's model, always the same version. Every file is checked.
while read -r sum f; do
    [ -f "$original/$f" ] || { curl -fL --create-dirs -o "$original/$f.part" "$cohere/$f" && mv "$original/$f.part" "$original/$f"; }
    (cd "$original" && echo "$sum  $f" | sha256sum -c --quiet)
done <<'EOF'
257e3681520efc671c34dc065cb04efdb93cb0688ace7654ea2662e5ee506d95  config.json
e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5  tokenizer.json
c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773  processor_config.json
d385b32b139031cd70ae6d5010b6ad47803e4e5e672418a8e2a10353eddb09bf  special_tokens_map.json
66f1c7bee7c16a0ec29b660a9c178693aa3aebc527b5b49491eae5485f947bf4  generation_config.json
54a355aeca36937a3152140f93316847497717c68bdcbd534ec0db154812746c  chat_template.jinja
f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587  alignment_tokenizer/tokenizer.json
0c661b8af99274bf302673793b8e85ae90050d330a8be42cf121f61c64c75f68  alignment_tokenizer/tokenizer_config.json
4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14  model.safetensors
EOF

# 2. The settings of the GGUF: the first 2 MiB of the file that transcribe.cpp publishes (GGUF.md
#    says why). pack_gguf.py checks them.
head=$cache/transcribe_cpp_head.bin
[ -f "$head" ] || { curl -fL -r 0-2097151 -o "$head.part" \
    $hf/handy-computer/cohere-transcribe-2.0-nano-gguf/resolve/e964315c3683c5c767418452ccce0819f455ac11/cohere-transcribe-2.0-nano-Q4_K_M.gguf && mv "$head.part" "$head"; }

# 3. Round the weights to 4 and 8 bits, in the layout of our engine.
gcc -O3 -march=x86-64-v3 -fopenmp -shared -fPIC -o libq4f_quant.so q4f_quant.c -lm
"$py" pack_web_cohere.py "$original" "$cache/engine/cohere-nano-q4f"

# 4. The same numbers as a GGUF file.
"$py" pack_gguf.py "$original" "$cache/engine/cohere-nano-q4f" "$head" "$gguf"

if echo "$expected  $gguf" | sha256sum -c --status; then
    echo "Same file as ours, byte for byte: $gguf"
else
    echo "The file was made, but it differs from ours: $gguf" >&2
    exit 1
fi

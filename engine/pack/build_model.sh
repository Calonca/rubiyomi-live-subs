#!/usr/bin/env bash
# Makes the folder that goes on the model's page (one GGUF and its texts), and the small models
# and checksums that ship inside the extension, all from the official models.
#
#   engine/pack/build_model.sh [OUT]      default ~/.cache/rubiyomi-live-subs/model
#
# Needs what build_gguf.sh needs, and takes the same PYTHON=... and ORIGINAL=...
# It rewrites engine/weights/ and extension/model.json; both come out as they are in git.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:-$HOME/.cache/rubiyomi-live-subs/model}
py=${PYTHON:-python3}
up=$HOME/.cache/rubiyomi-live-subs/upstream
original=${ORIGINAL:-$up/cohere-transcribe-2.0-nano}
hf=https://huggingface.co
mkdir -p "$out"
out=$(cd "$out" && pwd)

# The speech model. This also downloads and checks Cohere's model, and leaves the engine's files in $up/engine.
engine/pack/build_gguf.sh "$out"
"$py" engine/pack/make_model_json.py "$up/engine/cohere-nano-q4f" "$out/cohere-transcribe-2.0-nano-Q4_1.gguf" extension/model.json

# The small models: word timing (from the same original), finding speech, changes of speaker.
get() { # file, sha256, address
    [ -f "$up/$1" ] || { curl -fL --create-dirs -o "$up/$1.part" "$3" && mv "$up/$1.part" "$up/$1"; }
    echo "$2  $up/$1" | sha256sum -c --quiet
}
get silero_vad.onnx f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31 https://github.com/snakers4/silero-vad/raw/v6.3/src/silero_vad/data/silero_vad.onnx
get pyannote_seg3.onnx 057ee564753071c0b09b5b611648b50ac188d50846bff5f01e9f7bbf1591ea25 $hf/onnx-community/pyannote-segmentation-3.0/resolve/733a93b6473d019a773298e08cefa686894b1854/onnx/model.onnx
small=$(mktemp -d)
trap 'rm -rf "$small"' EXIT
"$py" engine/pack/pack_cohere_ctc.py --snap "$original" --out "$small/cohere_nano_ctc_q8f.bin"
"$py" engine/pack/pack_silero_vad.py --onnx "$up/silero_vad.onnx" --out "$small/silero_vad_v5_16k.bin"
"$py" engine/pack/pack_pyannote_seg3.py --onnx "$up/pyannote_seg3.onnx" --out "$small/pyannote_seg3_q8.bin"
(cd "$small" && sha256sum -c <<'SUMS')
274bf4f6ac2f08ecdef24ee50ca0e48e40e7995fcc4b12740ba706f657d76061  cohere_nano_ctc_q8f.bin
d6adab07ce8d2a2eb3ee0a95a6da751a77dd84f0bc11ac17f1c55e37354185c8  silero_vad_v5_16k.bin
1728b0307300508f4abb95201ea6d133fd1b995335be9e2d85a5afc795a299a5  pyannote_seg3_q8.bin
SUMS
cp "$small"/*.bin engine/weights/

cp model/README.md model/NOTICE model/LICENSE "$out/"
(cd "$out" && sha256sum cohere-transcribe-2.0-nano-Q4_1.gguf LICENSE NOTICE README.md >SHA256SUMS)

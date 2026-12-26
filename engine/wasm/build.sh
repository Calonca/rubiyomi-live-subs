#!/usr/bin/env bash
# Compiles the engine's C code to WebAssembly in a throwaway podman container.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
OUT_JS="engine/wasm/asr_wasm.js"
OUT_WASM="engine/wasm/asr_wasm.wasm"
EMSDK_IMAGE="${EMSDK_IMAGE:-docker.io/emscripten/emsdk:7.0.5}"
CONTAINER_NAME="live-subs-emsdk-$$"

EXPORTED_FUNCS='["_wasm_alloc","_wasm_free","_wasm_session_create","_wasm_session_set_opts_json","_wasm_session_reset","_wasm_session_destroy","_wasm_session_pcm_buf","_wasm_session_pcm_cap","_wasm_session_out_toks_buf","_wasm_session_out_toks_cap","_wasm_live_ingest","_wasm_live_commit_gpu","_wasm_live_finish","_wasm_ahead_piece","_wasm_live_get_plan","_wasm_cohere_mel","_wasm_decode_cohere_toks","_wasm_diar_create","_wasm_diar_destroy","_wasm_session_attach_diar","_wasm_diar_find_cuts","_wasm_ctc_create","_wasm_ctc_destroy","_wasm_session_attach_ctc","_wasm_live_prepare_ctc","_wasm_live_align_ctc"]'
EXPORTED_RUNTIME='["HEAPU8","HEAPF32","HEAP32","HEAPU32","UTF8ToString"]'

EMCC_ARGS=(
    -O3
    -msimd128
    -flto
    -Wall
    -Wextra
    -Iengine/src
    -Iengine/wasm
    engine/src/c2a_mel.c
    engine/src/q3a_vad.c
    engine/src/c2a_diar.c
    engine/src/c2a_ctc.c
    engine/src/lines.c
    engine/wasm/asr_wasm_api.c
    -o "$OUT_JS"
    -sMODULARIZE=1
    -sEXPORT_ES6=1
    -sENVIRONMENT=web,worker,node
    -sALLOW_MEMORY_GROWTH=1
    -sINITIAL_MEMORY=16777216
    -sSTACK_SIZE=262144
    -sFILESYSTEM=0
    -sDYNAMIC_EXECUTION=0
    -sNO_EXIT_RUNTIME=1
    -sMALLOC=emmalloc
    -sEXPORTED_FUNCTIONS="$EXPORTED_FUNCS"
    -sEXPORTED_RUNTIME_METHODS="$EXPORTED_RUNTIME"
)

CMD=(
    podman run --rm --network none
    --name "$CONTAINER_NAME"
    --security-opt label=disable
    -v "$ROOT_DIR:/work"
    -w /work
    "$EMSDK_IMAGE"
    emcc "${EMCC_ARGS[@]}"
)

echo "Building $OUT_JS and $OUT_WASM with $EMSDK_IMAGE"
"${CMD[@]}"

chmod 644 "$ROOT_DIR/$OUT_JS" "$ROOT_DIR/$OUT_WASM"
ls -lh "$ROOT_DIR/$OUT_JS" "$ROOT_DIR/$OUT_WASM"

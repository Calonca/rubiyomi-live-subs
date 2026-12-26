# The speech engine

Runs Cohere Transcribe 2 Nano in the browser, in two halves:

| Folder | What it is |
|---|---|
| `src/`, `wasm/` | C, compiled to WebAssembly: finding speech, mel spectrogram, changes of speaker, word timing, and when a line is final. `wasm/asr_wasm_api.h` is the interface. |
| `webgpu/` | The model itself: `webgpu_cohere.js` and its shaders. `shaders_common` and `shaders_cohere` work everywhere; `shaders_sub_f16` and `shaders_columns` are faster versions for cards that support them. |
| `weights/` | The small models that ship inside the extension: finding speech (Silero VAD), changes of speaker (pyannote), word timing (from Cohere's model). |
| `pack/` | Makes all model files from the official ones. `web_format.md` describes what the engine reads, `GGUF.md` the file that is published. |

`wasm/build.sh` compiles the C code with a fixed Emscripten version in a podman container.
`tool/build.sh files` copies everything into the extension.
`src/lines.c` cuts text into lines and can be used without the rest; `src/test_lines.c` checks it.

`pack/build_model.sh` downloads the official models, checks them, and makes the folder that is on
[the model's page](../model/README.md) and the files in `weights/`. Both come out the same byte
for byte as the published ones.

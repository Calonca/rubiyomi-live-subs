# `asr-web-v1` WebGPU Weight Bundle Specification (Cohere Transcribe 2 Nano + Silero VAD v5)

This document specifies the exact binary layout, quantization math, alignment rules, and tensor names for the **`asr-web-v1`** browser bundle format read by `engine/webgpu`, `engine/wasm` and `extension/model_cache.js`.

The speech model is not published in this format: the extension downloads it as a GGUF ([GGUF.md](GGUF.md)) and `extension/gguf.js` makes these files from it, byte for byte. `extension/model.json` is their `manifest.json`, with the GGUF's name, size and checksums added (`make_model_json.py`).

---

## 1. Directory Layout & Sharding Rules

Each packed model variant lives in its own directory:

```text
cohere-nano-q4f/
├── manifest.json     # Format metadata, hyperparameters, shard SHA-256s, tensor directory
├── meta.bin          # Single-call WASM metadata bundle (C2WM v1: mel_fb + tokenizer)
├── shard_00.bin      # <= 60 MiB (62,914,560 bytes), starts with all small F32 tensors
├── shard_01.bin      # <= 60 MiB
└── ...
```

**Hard invariants (enforced by `pack_web_cohere.py`):**
- **Shard cap:** every `shard_XX.bin` is strictly **`<= 62,914,560` bytes (60 MiB)** so every shard binds cleanly as a single WebGPU `GPUBuffer` well below the WebGPU minimum `maxStorageBufferBindingSize` (128 MiB) and caches cleanly in browser OPFS / Cache API.
- **Buffer offset alignment:** every tensor's `offset` within its shard satisfies **`offset % 256 == 0`** (WebGPU `minStorageBufferOffsetAlignment = 256`). Every shard byte length is padded to a multiple of 256 bytes.
- **Endianness:** all integer and floating-point values are **little-endian** (matching x86-64, ARM64, WASM, and WebGPU WGSL).
- **Word-timing head:** `aux_ctc` is packed apart (`pack_cohere_ctc.py`, into `engine/weights/cohere_nano_ctc_q8f.bin`), not in these shards.

---

## 2. WGSL-Fast Quantized Block Formats (100% 32-bit Aligned)

All quantized 2D weight matrices have shape `[N, K]` in row-major order with **`K % 256 == 0`** (true natively for every linear matrix in Cohere Transcribe 2 Nano — zero K-padding required). Row `r` (`0 <= r < N`) consists of `nb = K / 256` contiguous blocks.

### 2.1 `q4f` — 4.5 bits/weight (144 bytes = 36 `u32` per 256 weights)

Each 256-weight block is divided into **4 sub-blocks** (`sb = 0..3`) of **64 contiguous weights** each:

| Byte range | `u32` range | Field | Type | Description |
|---:|---:|---|---|---|
| `0..7` | `0..1` | `d[4]` | `float16[4]` | Per-sub-block scale (`sb = 0..3`) |
| `8..15` | `2..3` | `m[4]` | `float16[4]` | Per-sub-block minimum/offset (`sb = 0..3`) |
| `16..143` | `4..35` | `qs[32]` | `uint32[32]` | 8 × 4-bit unsigned nibbles per `u32` (8 words per 64-weight sub-block) |

**Exact dequantization math (linear WGSL nibble order):**
For weight index `i` in `0..255`:
```text
sb = i >> 6                                 // sub-block 0..3
q  = (qs[i >> 3] >> ((i & 7) * 4)) & 0xF    // unsigned integer 0..15
w  = f32(d[sb]) * f32(q) + f32(m[sb])
```

The shaders read it in `engine/webgpu/shaders_common.wgsl` (`matmul_q4f_gemv` is the plainest one).

**Quantizer:** Lloyd-Max MSE-optimal clipped-span + closed-form linear least-squares `(d, m)` refinement per 64-weight sub-block, scored under exact IEEE-754 FP16-rounded `(d, m)` (~+2.0 dB SNR over naive min/max at zero extra storage cost).

### 2.2 `q8f` — 8.5 bits/weight (272 bytes = 68 `u32` per 256 weights)

Each 256-weight block is divided into **8 sub-blocks** (`sb = 0..7`) of **32 contiguous weights** each:

| Byte range | `u32` range | Field | Type | Description |
|---:|---:|---|---|---|
| `0..15` | `0..3` | `d[8]` | `float16[8]` | Per-sub-block scale (`sb = 0..7`) |
| `16..271` | `4..67` | `qs[256]` | `int8[256]` | Signed 8-bit quantized weights (`q in -127..127`) |

**Exact dequantization math:**
For weight index `i` in `0..255`:
```text
sb = i >> 5                   // sub-block 0..7
w  = f32(d[sb]) * f32(qs[i])  // qs[i] in [-127, 127]
```

Because `q` is never -128, `unpack4x8snorm(word)` is exactly `q / 127` (`matmul_q8f_gemv`).

### 2.3 `f32` — 32 bits/weight (4 bytes/element)

Raw contiguous little-endian IEEE-754 `float32` used for all RMSNorm scales, biases, subsampler Conv2D weights, and BatchNorm-folded depthwise Conv1D kernels (~2.86 MiB total).

---

## 3. `meta.bin` (`C2WM` v1) — Single-Call WASM Metadata Bundle

`meta.bin` (~348 KiB) packs the Slaney mel filterbank and pre-decoded SentencePiece vocabulary in one 256-byte-aligned binary blob so WASM loads it in a single `fetch()` call.

**Fixed 64-byte header (`c2wm_header_t`, offsets `0..63`):**

| Offset | Type | Field | Value (Cohere Nano) |
|---:|---|---|---|
| `0` | `u32` | `magic` | `0x4D573243` (`"C2WM"`) |
| `4` | `u32` | `version` | `1` |
| `8` | `u32` | `vocab_size` | `16384` |
| `12` | `u32` | `mel_bins` | `128` |
| `16` | `u32` | `fft_bins` | `257` |
| `20` | `u32` | `reserved0` | `0` |
| `24` | `u32` | `mel_fb_off` | `256` |
| `28` | `u32` | `mel_fb_bytes` | `131584` (`128 * 257 * 4`) |
| `32` | `u32` | `tok_pieces_off` | `131840` (256B-aligned) |
| `36` | `u32` | `tok_pieces_bytes` | `131072` (`16384 * 8`) |
| `40` | `u32` | `tok_pool_off` | `262912` (256B-aligned) |
| `44` | `u32` | `tok_pool_bytes` | `84532` (exact UTF-8 pool length) |
| `48` | `f32` | `preemphasis` | `0.97` |
| `52` | `f32` | `log_zero_guard` | `5.960464477539063e-8` (`2^-24`) |
| `56` | `f32` | `rms_eps` | `2.44140625e-10` |
| `60` | `f32` | `rope_theta` | `10000.0` |

**Token table (`tok_pieces` + `tok_pool`):**
Each entry in `tok_pieces[16384]` is 8 bytes:
```c
typedef struct {
    uint32_t str_off;   /* byte offset into tok_pool */
    uint16_t str_len;   /* UTF-8 byte length ('▁' -> ' ', <0xHH> -> raw byte) */
    uint16_t flags;     /* bit 0 = is_special */
} c2af_tok_piece_t;
```

**Mel preprocessing parameters (matching `engine/src/c2a_mel.c` & HF `AutoProcessor`):**
- Sample rate: `16000 Hz`, mono `float32` in `[-1, 1]`.
- Preemphasis: `y[0] = x[0]`, `y[i] = x[i] - 0.97 * x[i-1]`, zero-padded `256` samples on both sides.
- STFT: `n_fft = 512`, `win_length = 400`, `hop_length = 160`, symmetric Hann window (`periodic=False`) centered in 512 (`pad = 56` each side).
- Power spectrum `|FFT|^2` (`257` bins) × `mel_fb[128, 257]`, then `log(val + 2^-24)`.
- Per-mel-bin zero-mean / unit-std normalization with Bessel correction (`L0 - 1`, `eps = 1e-5`).

---

## 4. `manifest.json` Schema

```json
{
  "format": "asr-web-v1",
  "arch": "cohere-nano",
  "quant": "q4f-mixed",
  "source_model": "CohereLabs/cohere-transcribe-2.0-nano",
  "source_revision": "d99838e261282b5198596c33d7a106ca66230ff0",
  "license": "Apache-2.0",
  "total_bytes": 262378752,
  "shard_max_bytes": 62914560,
  "alignment": 256,
  "hparams": { "...": "..." },
  "shards": [
    { "file": "shard_00.bin", "bytes": 62800000, "sha256": "..." }
  ],
  "meta": { "file": "meta.bin", "bytes": 347648, "sha256": "...", "magic": "C2WM", "version": 1 },
  "tensors": [
    { "name": "sub.c0.w", "dtype": "f32", "shape": [256, 9], "shard": 0, "offset": 0, "nbytes": 9216 }
  ]
}
```

---

## 5. Complete Cohere Transcribe 2 Nano Tensor Directory

### 5.1 Subsampler (8× temporal + 8× frequency downsampling)
| Tensor name | Shape | Type | Notes |
|---|---|---|---|
| `sub.c0.w`, `sub.c0.b` | `[256, 9]`, `[256]` | `f32` | Conv2d(1→256, 3×3, s=2, p=1) + SiLU |
| `sub.dw2.w`, `sub.dw2.b` | `[256, 9]`, `[256]` | `f32` | Depthwise Conv2d(256, 3×3, s=2, p=1) |
| `sub.pw3.w`, `sub.pw3.b` | `[256, 256]`, `[256]` | `f32` | Pointwise Conv2d(256→256, 1×1) + SiLU |
| `sub.dw5.w`, `sub.dw5.b` | `[256, 9]`, `[256]` | `f32` | Depthwise Conv2d(256, 3×3, s=2, p=1) |
| `sub.pw6.w`, `sub.pw6.b` | `[256, 256]`, `[256]` | `f32` | Pointwise Conv2d(256→256, 1×1) + SiLU |
| `sub.lin.w` | `[768, 4096]` | **`q8f`** | Columns pre-permuted `(C=256, F=16) → (F=16, C=256)` |
| `sub.lin.b` | `[768]` | `f32` | Linear projection bias |

### 5.2 FastConformer Encoder (`l = 0..23`, `D=768`, `FF=2304`, `H=8`, `Hd=96`, `K_conv=9`)
| Tensor name | Shape | Type | Notes |
|---|---|---|---|
| `enc.{l}.norm_ff1.w` | `[768]` | `f32` | Pre-FF1 RMSNorm |
| `enc.{l}.ff1_gu.w`, `.b` | `[4608, 768]`, `[4608]` | `q4f` / `f32` | Fused `[gate(2304); up(2304)]` |
| `enc.{l}.ff1_down.w`, `.b` | `[768, 2304]`, `[768]` | `q4f` / `f32` | Residual scaled by `0.5` |
| `enc.{l}.norm_attn.w` | `[768]` | `f32` | Pre-attention RMSNorm |
| `enc.{l}.attn_qkv.w` | `[2304, 768]` | `q4f` | Fused `[Q(768); K(768); V(768)]`, no bias |
| `enc.{l}.q_norm.w`, `k_norm.w` | `[96]`, `[96]` | `f32` | Per-head QK RMSNorm before RoPE |
| `enc.{l}.attn_o.w`, `.b` | `[768, 768]`, `[768]` | `q4f` / `f32` | Output projection |
| `enc.{l}.norm_conv.w` | `[768]` | `f32` | Pre-conv RMSNorm |
| `enc.{l}.conv_pw1.w`, `.b` | `[1536, 768]`, `[1536]` | `q4f` / `f32` | GLU input pointwise conv |
| `enc.{l}.conv_dw.w`, `.b` | `[768, 9]`, `[768]` | `f32` | **FP64 BatchNorm1d (`eps=1e-5`) pre-folded** |
| `enc.{l}.conv_pw2.w`, `.b` | `[768, 768]`, `[768]` | `q4f` / `f32` | Output pointwise conv |
| `enc.{l}.norm_ff2.w` | `[768]` | `f32` | Pre-FF2 RMSNorm |
| `enc.{l}.ff2_gu.w`, `.b` | `[4608, 768]`, `[4608]` | `q4f` / `f32` | Fused `[gate(2304); up(2304)]` |
| `enc.{l}.ff2_down.w`, `.b` | `[768, 2304]`, `[768]` | `q4f` / `f32` | Residual scaled by `0.5` |
| `enc.out_norm.w` | `[768]` | `f32` | Final encoder RMSNorm |

### 5.3 Bridge, Tied Embeddings & Transformer Decoder (`l = 0..3`, `D=1024`, `FF=3072`, `Q=8`, `KV=4`, `Hd=128`)
| Tensor name | Shape | Type | Notes |
|---|---|---|---|
| `mm_proj.w` | `[1024, 768]` | **`q8f`** | Encoder→decoder linear bridge (no bias) |
| `embed.w` | `[16384, 1024]` | **`q8f`** | Tied token embeddings + LM head |
| `dec.{l}.input_ln.w` | `[1024]` | `f32` | Pre-self-attn RMSNorm |
| `dec.{l}.self_qkv.w` | `[2048, 1024]` | `q4f` | Fused `[Q(1024); K(512); V(512)]` (GQA-2) |
| `dec.{l}.self_q_norm.w`, `self_k_norm.w` | `[128]`, `[128]` | `f32` | Per-head QK RMSNorm before RoPE |
| `dec.{l}.self_o.w` | `[1024, 1024]` | `q4f` | Self-attn output projection |
| `dec.{l}.post_attn_ln.w` | `[1024]` | `f32` | Pre-cross-attn RMSNorm |
| `dec.{l}.cross_kv.w` | `[2048, 1024]` | `q4f` | Fused `[K(1024); V(1024)]` (8 heads) |
| `dec.{l}.cross_q.w` | `[1024, 1024]` | `q4f` | Cross-attn query projection |
| `dec.{l}.cross_q_norm.w`, `cross_k_norm.w` | `[128]`, `[128]` | `f32` | Per-head cross QK RMSNorm (no RoPE) |
| `dec.{l}.cross_o.w` | `[1024, 1024]` | `q4f` | Cross-attn output projection |
| `dec.{l}.final_ln.w` | `[1024]` | `f32` | Pre-MLP RMSNorm |
| `dec.{l}.mlp_gu.w` | `[6144, 1024]` | `q4f` | Fused `[gate(3072); up(3072)]` |
| `dec.{l}.mlp_down.w` | `[1024, 3072]` | `q4f` | SwiGLU down projection |
| `dec.final_norm.w` | `[1024]` | `f32` | Final decoder RMSNorm before tied LM head |

---

## 6. Silero VAD v5 (`engine/weights/silero_vad_v5_16k.bin`)

1,238,540 bytes: `"SV5F"`, a u32 version (1) and 309,633 FP32 weights. It ships inside the extension.

Exact tensor layout matches `engine/src/q3a_vad.c` (16 kHz, 512-sample / 32 ms hop + 64-sample context + 64-sample reflect pad → STFT + 4× Conv1D + 128-dim LSTMCell + linear sigmoid head), running directly in WASM on CPU at <0.2 ms/frame.

#!/usr/bin/env python3
"""Rounds Cohere's model to 4 and 8 bits, in the files our WebGPU engine reads.

    python3 pack_web_cohere.py ORIGINAL OUT

ORIGINAL  folder with the files of CohereLabs/cohere-transcribe-2.0-nano
OUT       folder to write: shard_NN.bin (the weights), meta.bin (sound filter and token texts), manifest.json

What happens to the weights:
  - matrices of the encoder and decoder layers: 4 bits per weight ("q4f"). Every 64 weights share a
    scale d and an offset m, both float16: w = d * q + m, q in 0..15. 256 weights take 144 bytes:
      0..7 d[4], 8..15 m[4], 16..143 the q, eight to a 32-bit word, the first in the lowest bits
  - token table, bridge to the decoder and the layer after the first convolutions: 8 bits ("q8f").
    Every 32 weights share a scale d, float16: w = d * q, q in -127..127. 256 weights take 272 bytes:
      0..15 d[8], 16..271 the q
  - all small ones (norms, biases, convolutions): float32, unchanged, except that the batch norm of each
    layer is worked into the convolution before it
The choice of d, m and q is made in C (q4f_quant.c, built by build_gguf.sh). pack_gguf.py puts the
result into the GGUF.
"""

import ctypes
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoProcessor

ALIGN = 256
SHARD_MAX_BYTES = 60 * 1024 * 1024  # 62,914,560 bytes (< 128 MiB WebGPU min maxStorageBufferBindingSize)
ENC_LAYERS = 24
DEC_LAYERS = 4
VOCAB_SIZE = 16384
C2WM_MAGIC = 0x4D573243  # "C2WM" little-endian
C2WM_VERSION = 1
SOURCE_REVISION = "d99838e261282b5198596c33d7a106ca66230ff0"  # build_gguf.sh downloads and checks this one

SPECIAL_TOKENS = {
    "unk": 0,
    "nospeech": 1,
    "pad": 2,
    "eos": 3,
    "bos": 4,
    "pnc": 5,
    "nopnc": 6,
    "soc": 7,
    "unklang": 21,
    "ar": 28,
    "zh": 50,
    "nl": 60,
    "en": 62,
    "fr": 69,
    "de": 76,
    "el": 77,
    "it": 97,
    "ja": 98,
    "ko": 110,
    "pl": 148,
    "pt": 149,
    "es": 169,
    "vi": 194,
    "verbatim": 221,
    "clean": 222,
    "start": 13764,
}


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------- Quantizer in C (q4f_quant.c) ----------------

def quantize(w: np.ndarray, dtype: str) -> Tuple[bytes, float, float]:
    """A matrix [N, K] as q4f or q8f: its bytes, the sum of squared errors, the sum of squared weights."""
    assert w.ndim == 2 and w.shape[1] % 256 == 0, f"Bad shape {w.shape}"
    path = Path(__file__).resolve().parent / "libq4f_quant.so"
    if not path.exists():
        raise SystemExit(f"{path} is missing: engine/pack/build_gguf.sh builds it from q4f_quant.c")
    lib = ctypes.CDLL(str(path))
    N, K = w.shape
    w = np.ascontiguousarray(w, dtype=np.float32)
    out = np.empty(N * (K // 256) * {"q4f": 144, "q8f": 272}[dtype], dtype=np.uint8)
    se, ss = ctypes.c_double(0.0), ctypes.c_double(0.0)
    run = {"q4f": lib.quant_q4f_f32, "q8f": lib.quant_q8f_f32}[dtype]
    run.restype = None
    run(ctypes.c_void_p(w.ctypes.data), ctypes.c_void_p(out.ctypes.data), ctypes.c_int64(N), ctypes.c_int64(K),
        ctypes.byref(se), ctypes.byref(ss))
    return out.tobytes(), se.value, ss.value


# ---------------- Tokenizer & meta.bin Builder ----------------

def build_tok_table(tok_json_path: Path, vocab_size: int = VOCAB_SIZE) -> Tuple[bytes, bytes]:
    """[16384] c2af_tok_piece_t + UTF-8 byte pool."""
    tok = json.load(open(tok_json_path, "r", encoding="utf-8"))
    special_ids = {a["id"] for a in tok.get("added_tokens", []) if a.get("special", False)}
    vocab = tok["model"]["vocab"]
    id_to_piece = [""] * vocab_size
    if isinstance(vocab, dict):
        for piece, tid in vocab.items():
            if 0 <= tid < vocab_size:
                id_to_piece[tid] = piece
    else:
        for tid, item in enumerate(vocab[:vocab_size]):
            id_to_piece[tid] = item[0] if isinstance(item, list) else item

    for a in tok.get("added_tokens", []):
        tid = a["id"]
        if 0 <= tid < vocab_size:
            id_to_piece[tid] = a["content"]

    pool = bytearray()
    entries = bytearray()
    byte_re = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")
    for tid in range(vocab_size):
        piece = id_to_piece[tid]
        is_spec = 1 if tid in special_ids else 0
        m = byte_re.match(piece)
        if m:
            raw = bytes([int(m.group(1), 16)])
        else:
            raw = piece.replace("\u2581", " ").encode("utf-8")
        off = len(pool)
        pool.extend(raw)
        entries.extend(struct.pack("<IHH", off, len(raw), is_spec))
    return bytes(entries), bytes(pool)


def build_meta_bin(
    mel_fb: np.ndarray,
    tok_pieces: bytes,
    tok_pool: bytes,
    rms_eps: float,
    rope_theta: float,
    preemphasis: float = 0.97,
    log_zero_guard: float = float(2.0 ** -24),
) -> bytes:
    """Build single-call WASM metadata bundle (64B C2WM header + 256B-aligned blobs)."""
    assert mel_fb.shape == (128, 257) and mel_fb.dtype == np.float32
    mel_bytes = np.ascontiguousarray(mel_fb, dtype=np.float32).tobytes()
    assert len(tok_pieces) == VOCAB_SIZE * 8

    mel_off = ALIGN  # 256
    tok_p_off = align_up(mel_off + len(mel_bytes), ALIGN)
    tok_s_off = align_up(tok_p_off + len(tok_pieces), ALIGN)
    total_sz = align_up(tok_s_off + len(tok_pool), ALIGN)

    buf = bytearray(total_sz)
    hdr = struct.pack(
        "<12I4f",
        C2WM_MAGIC,
        C2WM_VERSION,
        VOCAB_SIZE,
        128,
        257,
        0,
        mel_off,
        len(mel_bytes),
        tok_p_off,
        len(tok_pieces),
        tok_s_off,
        len(tok_pool),
        float(preemphasis),
        float(log_zero_guard),
        float(rms_eps),
        float(rope_theta),
    )
    assert len(hdr) == 64
    buf[0:64] = hdr
    buf[mel_off : mel_off + len(mel_bytes)] = mel_bytes
    buf[tok_p_off : tok_p_off + len(tok_pieces)] = tok_pieces
    buf[tok_s_off : tok_s_off + len(tok_pool)] = tok_pool
    return bytes(buf)


# ---------------- Sharded Tensor Writer (<= 60 MiB, 256B aligned) ----------------

class ShardPacker:
    def __init__(self, max_shard_bytes: int = SHARD_MAX_BYTES, align: int = ALIGN):
        self.max_shard_bytes = max_shard_bytes
        self.align = align
        self.shards: List[bytearray] = [bytearray()]
        self.tensors: List[dict] = []

    def add_tensor(self, name: str, dtype: str, shape: List[int], raw: bytes) -> None:
        nbytes = len(raw)
        assert nbytes <= self.max_shard_bytes, f"Tensor {name} ({nbytes} B) exceeds shard cap {self.max_shard_bytes}"
        cur = self.shards[-1]
        off = align_up(len(cur), self.align)
        if off + nbytes > self.max_shard_bytes:
            # Finalize current shard (256B aligned) and open next
            if len(cur) > 0:
                pad_end = align_up(len(cur), self.align) - len(cur)
                if pad_end and len(cur) + pad_end <= self.max_shard_bytes:
                    cur.extend(b"\x00" * pad_end)
            self.shards.append(bytearray())
            cur = self.shards[-1]
            off = 0
        if off > len(cur):
            cur.extend(b"\x00" * (off - len(cur)))
        assert len(cur) % self.align == 0
        cur.extend(raw)
        self.tensors.append({
            "name": name,
            "dtype": dtype,
            "shape": list(shape),
            "shard": len(self.shards) - 1,
            "offset": off,
            "nbytes": nbytes,
        })

    def finalize_shards(self) -> List[bytes]:
        out: List[bytes] = []
        for s in self.shards:
            pad_end = align_up(len(s), self.align) - len(s)
            if pad_end and len(s) + pad_end <= self.max_shard_bytes:
                s.extend(b"\x00" * pad_end)
            assert len(s) <= self.max_shard_bytes, f"Shard overflow: {len(s)} > {self.max_shard_bytes}"
            out.append(bytes(s))
        return out


# ---------------- Reading Cohere's model ----------------

def load_cohere_tensors(snap: Path) -> Tuple[List[Tuple[str, np.ndarray]], List[Tuple[str, np.ndarray]], dict, np.ndarray]:
    """Read model.safetensors directly and return:
       - f32_items: list of (name, float32 ndarray)
       - mat_items: list of (name, 2D float32 ndarray [N, K])
       - cfg: parsed config.json
       - mel_fb: [128, 257] float32 Slaney filterbank
    """
    cfg = json.load(open(snap / "config.json", "r", encoding="utf-8"))
    proc = AutoProcessor.from_pretrained(str(snap))
    mel_fb = np.ascontiguousarray(proc.feature_extractor.mel_filters.numpy(), dtype=np.float32)
    assert mel_fb.shape == (128, 257), mel_fb.shape

    f32_items: List[Tuple[str, np.ndarray]] = []
    mat_items: List[Tuple[str, np.ndarray]] = []

    with safe_open(str(snap / "model.safetensors"), framework="pt") as sf:
        def get_f32(k: str) -> np.ndarray:
            return sf.get_tensor(k).to(torch.float32).numpy()

        def get_f64(k: str) -> np.ndarray:
            return sf.get_tensor(k).to(torch.float64).numpy()

        # 1. Subsampler FP32 conv weights & biases
        f32_items.extend([
            ("sub.c0.w",  get_f32("encoder.pre_encode.conv.0.weight").reshape(256, 9)),
            ("sub.c0.b",  get_f32("encoder.pre_encode.conv.0.bias").reshape(256)),
            ("sub.dw2.w", get_f32("encoder.pre_encode.conv.2.weight").reshape(256, 9)),
            ("sub.dw2.b", get_f32("encoder.pre_encode.conv.2.bias").reshape(256)),
            ("sub.pw3.w", get_f32("encoder.pre_encode.conv.3.weight").reshape(256, 256)),
            ("sub.pw3.b", get_f32("encoder.pre_encode.conv.3.bias").reshape(256)),
            ("sub.dw5.w", get_f32("encoder.pre_encode.conv.5.weight").reshape(256, 9)),
            ("sub.dw5.b", get_f32("encoder.pre_encode.conv.5.bias").reshape(256)),
            ("sub.pw6.w", get_f32("encoder.pre_encode.conv.6.weight").reshape(256, 256)),
            ("sub.pw6.b", get_f32("encoder.pre_encode.conv.6.bias").reshape(256)),
            ("sub.lin.b", get_f32("encoder.pre_encode.out.bias").reshape(768)),
        ])

        # 2. Encoder per-layer FP32 small weights (with FP64 BatchNorm folding into depthwise conv)
        for l in range(ENC_LAYERS):
            p = f"encoder.layers.{l}"
            dw_w = get_f64(f"{p}.conv.depthwise_conv.weight").reshape(768, 9)
            dw_b = get_f64(f"{p}.conv.depthwise_conv.bias").reshape(768)
            bn_g = get_f64(f"{p}.conv.batch_norm.weight").reshape(768)
            bn_b = get_f64(f"{p}.conv.batch_norm.bias").reshape(768)
            bn_m = get_f64(f"{p}.conv.batch_norm.running_mean").reshape(768)
            bn_v = get_f64(f"{p}.conv.batch_norm.running_var").reshape(768)
            scale = bn_g / np.sqrt(bn_v + 1e-5)
            dw_w_folded = (dw_w * scale[:, None]).astype(np.float32)
            dw_b_folded = ((dw_b - bn_m) * scale + bn_b).astype(np.float32)

            f32_items.extend([
                (f"enc.{l}.norm_ff1.w",  get_f32(f"{p}.norm_feed_forward1.weight").reshape(768)),
                (f"enc.{l}.ff1_gu.b",    np.concatenate([
                    get_f32(f"{p}.feed_forward1.gate_proj.bias"),
                    get_f32(f"{p}.feed_forward1.up_proj.bias"),
                ]).reshape(4608)),
                (f"enc.{l}.ff1_down.b",  get_f32(f"{p}.feed_forward1.down_proj.bias").reshape(768)),
                (f"enc.{l}.norm_attn.w", get_f32(f"{p}.norm_self_att.weight").reshape(768)),
                (f"enc.{l}.q_norm.w",    get_f32(f"{p}.self_attn.q_norm.weight").reshape(96)),
                (f"enc.{l}.k_norm.w",    get_f32(f"{p}.self_attn.k_norm.weight").reshape(96)),
                (f"enc.{l}.attn_o.b",    get_f32(f"{p}.self_attn.linear_out.bias").reshape(768)),
                (f"enc.{l}.norm_conv.w", get_f32(f"{p}.norm_conv.weight").reshape(768)),
                (f"enc.{l}.conv_pw1.b",  get_f32(f"{p}.conv.pointwise_conv1.bias").reshape(1536)),
                (f"enc.{l}.conv_dw.w",   dw_w_folded),
                (f"enc.{l}.conv_dw.b",   dw_b_folded),
                (f"enc.{l}.conv_pw2.b",  get_f32(f"{p}.conv.pointwise_conv2.bias").reshape(768)),
                (f"enc.{l}.norm_ff2.w",  get_f32(f"{p}.norm_feed_forward2.weight").reshape(768)),
                (f"enc.{l}.ff2_gu.b",    np.concatenate([
                    get_f32(f"{p}.feed_forward2.gate_proj.bias"),
                    get_f32(f"{p}.feed_forward2.up_proj.bias"),
                ]).reshape(4608)),
                (f"enc.{l}.ff2_down.b",  get_f32(f"{p}.feed_forward2.down_proj.bias").reshape(768)),
            ])

        f32_items.append(("enc.out_norm.w", get_f32("encoder.final_norm.weight").reshape(768)))

        # 3. Decoder per-layer FP32 small weights
        for l in range(DEC_LAYERS):
            p = f"transf_decoder._decoder.layers.{l}"
            f32_items.extend([
                (f"dec.{l}.input_ln.w",     get_f32(f"{p}.self_norm.weight").reshape(1024)),
                (f"dec.{l}.self_q_norm.w",  get_f32(f"{p}.self_attention.q_norm.weight").reshape(128)),
                (f"dec.{l}.self_k_norm.w",  get_f32(f"{p}.self_attention.k_norm.weight").reshape(128)),
                (f"dec.{l}.post_attn_ln.w", get_f32(f"{p}.cross_norm.weight").reshape(1024)),
                (f"dec.{l}.cross_q_norm.w", get_f32(f"{p}.cross_attention.q_norm.weight").reshape(128)),
                (f"dec.{l}.cross_k_norm.w", get_f32(f"{p}.cross_attention.k_norm.weight").reshape(128)),
                (f"dec.{l}.final_ln.w",     get_f32(f"{p}.ffn_norm.weight").reshape(1024)),
            ])

        f32_items.append(("dec.final_norm.w", get_f32("transf_decoder._decoder.final_norm.weight").reshape(1024)))

        # 4. Quantized Matrices [N, K] (every K is an exact multiple of 256!)
        # Permute subsampler linear columns (C=256, F=16) -> (F=16, C=256)
        sub_lin_w = get_f32("encoder.pre_encode.out.weight").reshape(768, 256, 16)
        sub_lin_w = np.ascontiguousarray(sub_lin_w.transpose(0, 2, 1).reshape(768, 4096))
        mat_items.append(("sub.lin.w", sub_lin_w))

        for l in range(ENC_LAYERS):
            p = f"encoder.layers.{l}"
            mat_items.extend([
                (f"enc.{l}.ff1_gu.w", np.concatenate([
                    get_f32(f"{p}.feed_forward1.gate_proj.weight"),
                    get_f32(f"{p}.feed_forward1.up_proj.weight"),
                ], axis=0)),
                (f"enc.{l}.ff1_down.w", get_f32(f"{p}.feed_forward1.down_proj.weight")),
                (f"enc.{l}.attn_qkv.w", np.concatenate([
                    get_f32(f"{p}.self_attn.linear_q.weight"),
                    get_f32(f"{p}.self_attn.linear_k.weight"),
                    get_f32(f"{p}.self_attn.linear_v.weight"),
                ], axis=0)),
                (f"enc.{l}.attn_o.w",   get_f32(f"{p}.self_attn.linear_out.weight")),
                (f"enc.{l}.conv_pw1.w", get_f32(f"{p}.conv.pointwise_conv1.weight").reshape(1536, 768)),
                (f"enc.{l}.conv_pw2.w", get_f32(f"{p}.conv.pointwise_conv2.weight").reshape(768, 768)),
                (f"enc.{l}.ff2_gu.w", np.concatenate([
                    get_f32(f"{p}.feed_forward2.gate_proj.weight"),
                    get_f32(f"{p}.feed_forward2.up_proj.weight"),
                ], axis=0)),
                (f"enc.{l}.ff2_down.w", get_f32(f"{p}.feed_forward2.down_proj.weight")),
            ])

        mat_items.append(("mm_proj.w", get_f32("transf_decoder._decoder.encoder_bridge.weight")))
        mat_items.append(("embed.w",   get_f32("transf_decoder._decoder.embedding.token_embedding.weight")))

        for l in range(DEC_LAYERS):
            p = f"transf_decoder._decoder.layers.{l}"
            mat_items.extend([
                (f"dec.{l}.self_qkv.w", np.concatenate([
                    get_f32(f"{p}.self_attention.q_proj.weight"),
                    get_f32(f"{p}.self_attention.k_proj.weight"),
                    get_f32(f"{p}.self_attention.v_proj.weight"),
                ], axis=0)),
                (f"dec.{l}.self_o.w",   get_f32(f"{p}.self_attention.o_proj.weight")),
                (f"dec.{l}.cross_kv.w", np.concatenate([
                    get_f32(f"{p}.cross_attention.k_proj.weight"),
                    get_f32(f"{p}.cross_attention.v_proj.weight"),
                ], axis=0)),
                (f"dec.{l}.cross_q.w",  get_f32(f"{p}.cross_attention.q_proj.weight")),
                (f"dec.{l}.cross_o.w",  get_f32(f"{p}.cross_attention.o_proj.weight")),
                (f"dec.{l}.mlp_gu.w", np.concatenate([
                    get_f32(f"{p}.ffn.gate_proj.weight"),
                    get_f32(f"{p}.ffn.up_proj.weight"),
                ], axis=0)),
                (f"dec.{l}.mlp_down.w", get_f32(f"{p}.ffn.down_proj.weight")),
            ])

    return f32_items, mat_items, cfg, mel_fb


def pack_bundle(
    out_dir: Path,
    f32_items: List[Tuple[str, np.ndarray]],
    mat_items: List[Tuple[str, np.ndarray]],
    cfg: dict,
    mel_fb: np.ndarray,
    tok_pieces: bytes,
    tok_pool: bytes,
) -> None:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale shard files from previous runs
    for old in out_dir.glob("shard_*.bin"):
        old.unlink()

    rms_eps = float(cfg["encoder_config"]["rms_norm_eps"])
    rope_theta = float(cfg["encoder_config"]["rope_parameters"]["rope_theta"])
    preemphasis = 0.97
    log_zero_guard = float(2.0 ** -24)

    meta_bytes = build_meta_bin(
        mel_fb, tok_pieces, tok_pool,
        rms_eps=rms_eps, rope_theta=rope_theta,
        preemphasis=preemphasis, log_zero_guard=log_zero_guard,
    )
    meta_path = out_dir / "meta.bin"
    meta_path.write_bytes(meta_bytes)

    packer = ShardPacker(max_shard_bytes=SHARD_MAX_BYTES, align=ALIGN)

    # 1. Pack all small F32 tensors into shard_00.bin first (~2.9 MiB)
    for name, arr in f32_items:
        arr_c = np.ascontiguousarray(arr, dtype=np.float32)
        packer.add_tensor(name, "f32", list(arr_c.shape), arr_c.tobytes())

    # 2. Quantize & pack all 2D matrix tensors
    se_q8 = ss_q8 = 0.0
    se_q4 = ss_q4 = 0.0
    n_q8 = n_q4 = 0
    bytes_f32 = sum(t["nbytes"] for t in packer.tensors)
    bytes_q8 = bytes_q4 = 0

    for name, mat in mat_items:
        dt = "q8f" if name in ("embed.w", "sub.lin.w", "mm_proj.w") else "q4f"
        raw, se, ss = quantize(mat, dt)
        if dt == "q8f":
            se_q8 += se
            ss_q8 += ss
            n_q8 += 1
            bytes_q8 += len(raw)
        else:
            se_q4 += se
            ss_q4 += ss
            n_q4 += 1
            bytes_q4 += len(raw)
        packer.add_tensor(name, dt, list(mat.shape), raw)

    shards_bytes = packer.finalize_shards()
    shard_entries = []
    total_shard_bytes = 0
    for idx, sb in enumerate(shards_bytes):
        fname = f"shard_{idx:02d}.bin"
        (out_dir / fname).write_bytes(sb)
        shard_entries.append({
            "file": fname,
            "bytes": len(sb),
            "sha256": sha256_bytes(sb),
        })
        total_shard_bytes += len(sb)

    total_bytes = total_shard_bytes + len(meta_bytes)
    snr_q8 = 10.0 * math.log10(ss_q8 / (se_q8 + 1e-30))
    snr_q4 = 10.0 * math.log10(ss_q4 / (se_q4 + 1e-30))
    snr_all = 10.0 * math.log10((ss_q8 + ss_q4) / (se_q8 + se_q4 + 1e-30))

    manifest = {
        "format": "asr-web-v1",
        "arch": "cohere-nano",
        "quant": "q4f-mixed",
        "source_model": "CohereLabs/cohere-transcribe-2.0-nano",
        "source_revision": SOURCE_REVISION,
        "license": "Apache-2.0",
        "total_bytes": total_bytes,
        "shard_max_bytes": SHARD_MAX_BYTES,
        "alignment": ALIGN,
        "quant_stats": {
            "lloyd_max_q4f": True,
            "f32_bytes": bytes_f32,
            "q8f_bytes": bytes_q8,
            "q4f_bytes": bytes_q4,
            "q8f_tensors": n_q8,
            "q4f_tensors": n_q4,
            "snr_q8f_db": round(snr_q8, 3),
            "snr_q4f_db": round(snr_q4, 3),
            "snr_overall_db": round(snr_all, 3),
        },
        "hparams": {
            "enc_layers": ENC_LAYERS,
            "enc_dim": 768,
            "enc_ff": 2304,
            "enc_heads": 8,
            "enc_head_dim": 96,
            "enc_conv_k": 9,
            "sub_ch": 256,
            "subsampling_factor": 8,
            "mel_bins": 128,
            "fft_bins": 257,
            "n_fft": 512,
            "win_length": 400,
            "hop_length": 160,
            "sample_rate": 16000,
            "preemphasis": preemphasis,
            "log_zero_guard": log_zero_guard,
            "dec_layers": DEC_LAYERS,
            "dec_dim": 1024,
            "dec_ff": 3072,
            "dec_q_heads": 8,
            "dec_kv_heads": 4,
            "dec_head_dim": 128,
            "vocab_size": VOCAB_SIZE,
            "rms_eps": rms_eps,
            "rope_theta": rope_theta,
            "ff_residual_scale": 0.5,
            "tie_word_embeddings": True,
            "special_tokens": SPECIAL_TOKENS,
        },
        "shards": shard_entries,
        "meta": {
            "file": "meta.bin",
            "bytes": len(meta_bytes),
            "sha256": sha256_bytes(meta_bytes),
            "magic": "C2WM",
            "version": C2WM_VERSION,
        },
        "tensors": packer.tensors,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{out_dir}: {total_bytes:,} bytes in {len(shard_entries)} files, {time.perf_counter() - t0:.0f} s, "
          f"signal to rounding error {snr_all:.2f} dB")


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    original, out = map(Path, sys.argv[1:])
    f32_items, mat_items, cfg, mel_fb = load_cohere_tensors(original)
    tok_pieces, tok_pool = build_tok_table(original / "tokenizer.json", VOCAB_SIZE)
    pack_bundle(out, f32_items, mat_items, cfg, mel_fb, tok_pieces, tok_pool)


if __name__ == "__main__":
    main()

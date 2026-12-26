#!/usr/bin/env python3
"""
Pack Cohere Transcribe 2 Nano's native word-timestamp CTC head (`aux_ctc.heads.8.net.1`,
Apache-2.0) + precomputed decoder-token -> CTC-label mapping into a standalone optional
binary `cohere_nano_ctc_q8f.bin` ("C2CT" v1, 11.81 MiB, 8 bits per weight: Q8F in web_format.md).

Format ("C2CT" v1, little-endian, 256-byte aligned sections):
  Header (64 bytes):
    u32 magic          = 0x54433243 ("C2CT")
    u32 version        = 1
    u32 ctc_vocab_raw  = 14965
    u32 ctc_vocab_pad  = 14976 (multiple of 64 for WebGPU mm_q8f_wmma / mm_q8f_gemm)
    u32 enc_dim        = 768   (multiple of 256 for Q8F)
    u32 ctc_layer      = 8     (0-indexed Conformer block whose output feeds aux_ctc)
    u32 blank_id       = 14964
    u32 dec_vocab_size = 16384
    u32 w_off,       u32 w_bytes       (14976 * 3 * 272 = 12,220,416 B)
    u32 bias_off,    u32 bias_bytes    (14976 * 4 = 59,904 B, FP32; rows >= 14965 set to -1e9)
    u32 tok_map_off, u32 tok_map_bytes (u32 entries[16384] + u16 pool[...], bit-exact CTC map)
    u32 total_bytes, u32 flags         (2 = Q8F)

"""
import argparse
import hashlib
import json
import struct
import sys
import unicodedata
from pathlib import Path
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import pack_web_cohere as pwc  # noqa: E402

ALIGN = 256
C2CT_MAGIC = 0x54433243
C2CT_VERSION = 1
CTC_VOCAB_RAW = 14965
CTC_VOCAB_PAD = 14976
ENC_DIM = 768
CTC_LAYER = 8
BLANK_ID = 14964
DEC_VOCAB_SIZE = 16384


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def read_safetensors_tensor(st_path: Path, name: str) -> np.ndarray:
    with open(st_path, 'rb') as f:
        hlen = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        info = hdr[name]
        s0, s1 = info['data_offsets']
        f.seek(8 + hlen + s0)
        raw = f.read(s1 - s0)
    dtype = info['dtype']
    shape = info['shape']
    if dtype == 'BF16':
        u16 = np.frombuffer(raw, dtype='<u2').astype(np.uint32)
        arr = (u16 << 16).view('<f4')
    elif dtype == 'F16':
        arr = np.frombuffer(raw, dtype='<f2').astype(np.float32)
    elif dtype == 'F32':
        arr = np.frombuffer(raw, dtype='<f4').copy()
    else:
        raise ValueError(f"Unsupported dtype {dtype} for {name}")
    return arr.reshape(shape)


def build_dec_to_ctc_table(snap_dir: Path) -> bytes:
    """Precompute exact alignment_tokenizer labels for every Cohere decoder token 0..16383.
    Matches CohereAsrV2Processor._map_to_ctc_labels(text, no_space=True) bit-for-bit!"""
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(str(snap_dir), local_files_only=True)
    dec_tok = proc.tokenizer
    aln_tok = proc.alignment_tokenizer
    blank_id = aln_tok.convert_tokens_to_ids(proc.word_start_token)
    assert blank_id == BLANK_ID, f"Expected blank_id={BLANK_ID}, got {blank_id}"

    entries = np.zeros(DEC_VOCAB_SIZE, dtype='<u4')
    pool = []
    mapped_cnt = 0
    for tid in range(DEC_VOCAB_SIZE):
        tok_str = dec_tok.convert_ids_to_tokens(tid)
        if not tok_str or (tok_str.startswith('<') and tok_str.endswith('>')):
            continue
        piece = dec_tok.convert_tokens_to_string([tok_str])
        norm = unicodedata.normalize('NFKC', piece).casefold()
        labels = [int(x) for x in aln_tok.encode(norm, add_special_tokens=False) if int(x) != blank_id]
        if labels:
            n = min(len(labels), 255)
            off = len(pool)
            entries[tid] = (off << 8) | n
            pool.extend(labels[:n])
            mapped_cnt += 1

    pool_arr = np.array(pool, dtype='<u2')
    print(f"  tok_map: {mapped_cnt}/{DEC_VOCAB_SIZE} decoder tokens mapped -> {len(pool_arr)} u16 labels "
          f"({entries.nbytes + pool_arr.nbytes:,} B)")
    return entries.tobytes() + pool_arr.tobytes()


def pack_ctc(snap_dir: Path, out_bin: Path):
    st_path = snap_dir / 'model.safetensors'
    w_raw = read_safetensors_tensor(st_path, 'aux_ctc.heads.8.net.1.weight')  # [14965, 768, 1]
    b_raw = read_safetensors_tensor(st_path, 'aux_ctc.heads.8.net.1.bias')    # [14965]
    assert w_raw.shape == (CTC_VOCAB_RAW, ENC_DIM, 1), w_raw.shape
    assert b_raw.shape == (CTC_VOCAB_RAW,), b_raw.shape

    w_pad = np.zeros((CTC_VOCAB_PAD, ENC_DIM), dtype=np.float32)
    w_pad[:CTC_VOCAB_RAW, :] = w_raw[:, :, 0]
    b_pad = np.full((CTC_VOCAB_PAD,), -1e9, dtype=np.float32)
    b_pad[:CTC_VOCAB_RAW] = b_raw

    w_q_bytes, se, ss = pwc.quantize(w_pad, 'q8f')
    rel_rmse = np.sqrt(se / max(ss, 1e-12))
    print(f"  aux_ctc.heads.8: {len(w_q_bytes):,} B | rel_RMSE={rel_rmse:.5f}")

    bias_bytes = b_pad.astype('<f4').tobytes()
    tok_map_bytes = build_dec_to_ctc_table(snap_dir)

    w_off = align_up(64)
    b_off = align_up(w_off + len(w_q_bytes))
    t_off = align_up(b_off + len(bias_bytes))
    total_bytes = align_up(t_off + len(tok_map_bytes))

    buf = bytearray(total_bytes)
    struct.pack_into(
        '<16I', buf, 0,
        C2CT_MAGIC, C2CT_VERSION,
        CTC_VOCAB_RAW, CTC_VOCAB_PAD, ENC_DIM, CTC_LAYER, BLANK_ID, DEC_VOCAB_SIZE,
        w_off, len(w_q_bytes),
        b_off, len(bias_bytes),
        t_off, len(tok_map_bytes),
        total_bytes, 2,
    )
    buf[w_off:w_off + len(w_q_bytes)] = w_q_bytes
    buf[b_off:b_off + len(bias_bytes)] = bias_bytes
    buf[t_off:t_off + len(tok_map_bytes)] = tok_map_bytes

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    out_bytes = bytes(buf)
    out_bin.write_bytes(out_bytes)
    sha = hashlib.sha256(out_bytes).hexdigest()
    print(f"Packed {out_bin} ({total_bytes:,} B = {total_bytes / 1048576:.2f} MiB, sha256={sha[:16]}...)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snap', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()

    pack_ctc(args.snap, args.out)


if __name__ == '__main__':
    main()

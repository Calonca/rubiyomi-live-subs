#!/usr/bin/env python3
"""
Pack onnx-community/pyannote-segmentation-3.0 (MIT) FP32 model.onnx into a
self-contained, zero-dependency binary `pyannote_seg3_q8.bin` ("PYN3" v1) for
the WebAssembly engine (engine/src/c2a_diar.c).

Format ("PYN3" v1, little-endian, ~1.54 MiB):
  Header (64 bytes):
    u32 magic   = 0x334E5950 ("PYN3")
    u32 version = 1
    u32 flags   = 1 (bit0 = per-row symmetric INT8 Q8 heavy weights)
    u32 n_bytes = total file size in bytes
    u32 reserved[12]

  Section 1 — FP32 Front-End, Norms, Biases (all exact F32):
    wav_norm_w[1], wav_norm_b[1]
    conv0_w[80 * 256]          (each filter [251] zero-padded to 256 for v128 SIMD)
    conv0_sum[80]              (precomputed sum(conv0_w[c,:251]) for exact InstanceNorm folding)
    norm0_w[80], norm0_b[80]
    conv1_b[60], norm1_w[60], norm1_b[60]
    conv2_b[60], norm2_w[60], norm2_b[60]
    lstm_b[4][2][512]          (pre-summed Wb + Rb in ONNX IOFC gate order)
    lin0_b[128], lin1_b[128], cls_b[7]

  Section 2 — Per-Row Symmetric INT8 Q8 Matrices (each row padded to multiple of 16):
    For each matrix M(rows, cols_pad):
      f32 scales[rows]
      i8  q[rows * cols_pad]   (W_approx[r,c] = q[r,c] * scales[r])
    Order:
      conv1_w  [60,  400]  (transposed [out_c, k=5, in_c=80] -> contiguous time-major dot)
      conv2_w  [60,  304]  (transposed [out_c, k=5, in_c=60] = 300 padded -> 304)
      lstm0_ih [2, 512,  64] (60 padded -> 64)
      lstm0_hh [2, 512, 128]
      lstm1_ih [2, 512, 256]
      lstm1_hh [2, 512, 128]
      lstm2_ih [2, 512, 256]
      lstm2_hh [2, 512, 128]
      lstm3_ih [2, 512, 256]
      lstm3_hh [2, 512, 128]
      lin0_w   [128, 256]  (transposed from ONNX [256, 128])
      lin1_w   [128, 128]  (transposed from ONNX [128, 128])
      cls_w    [  7, 128]  (transposed from ONNX [128,   7])
"""
import argparse
import hashlib
import struct
from pathlib import Path
import numpy as np


# ---- Minimal zero-dep ONNX TensorProto extractor ----
def _read_varint(buf, i):
    val, shift = 0, 0
    while True:
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, i
        shift += 7


def _iter_fields(buf):
    i, n = 0, len(buf)
    while i < n:
        tag, i = _read_varint(buf, i)
        fnum, wt = tag >> 3, tag & 7
        if wt == 0:
            v, i = _read_varint(buf, i)
            yield fnum, wt, v
        elif wt == 1:
            yield fnum, wt, buf[i:i + 8]
            i += 8
        elif wt == 2:
            ln, i = _read_varint(buf, i)
            yield fnum, wt, buf[i:i + ln]
            i += ln
        elif wt == 5:
            yield fnum, wt, buf[i:i + 4]
            i += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt}")


def load_onnx_f32_initializers(onnx_path: Path) -> dict[str, np.ndarray]:
    data = onnx_path.read_bytes()
    graph_buf = None
    for fnum, wt, val in _iter_fields(data):
        if fnum == 7:
            graph_buf = val
            break
    assert graph_buf is not None, "Missing GraphProto in ONNX file"

    tensors = {}
    for fnum, wt, val in _iter_fields(graph_buf):
        if fnum != 5:
            continue
        dims = []
        dtype = 0
        name = ''
        raw = None
        floats = []
        for tf, tw, tv in _iter_fields(val):
            if tf == 1:
                if tw == 0:
                    dims.append(tv)
                elif tw == 2:
                    j = 0
                    while j < len(tv):
                        d, j = _read_varint(tv, j)
                        dims.append(d)
            elif tf == 2:
                dtype = tv
            elif tf == 4:
                if tw == 5:
                    floats.append(struct.unpack('<f', tv)[0])
                elif tw == 2:
                    floats.extend(np.frombuffer(tv, dtype='<f4').tolist())
            elif tf == 8:
                name = tv.decode('utf-8')
            elif tf == 9:
                raw = tv
        if dtype == 1:  # FLOAT
            if raw is not None:
                arr = np.frombuffer(raw, dtype='<f4').copy()
            else:
                arr = np.array(floats, dtype=np.float32)
            tensors[name] = arr.reshape(dims) if dims else arr
    return tensors


def quantize_rowwise_i8(w: np.ndarray, cols_pad: int) -> tuple[np.ndarray, np.ndarray]:
    """w: [rows, cols] float32 -> (scales[rows] f32, q[rows, cols_pad] i8)."""
    rows, cols = w.shape
    assert cols_pad >= cols and (cols_pad % 16) == 0
    amax = np.max(np.abs(w), axis=1).astype(np.float32)
    scales = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
    q_unpad = np.clip(np.rint(w / scales[:, None]), -127, 127).astype(np.int8)
    q = np.zeros((rows, cols_pad), dtype=np.int8)
    q[:, :cols] = q_unpad
    return scales, q


def pack_pyannote(onnx_path: Path, out_bin: Path):
    t = load_onnx_f32_initializers(onnx_path)

    # Check exact expected shapes
    conv0_w = t['/sincnet/conv1d.0/Concat_2_output_0']  # [80, 1, 251]
    assert conv0_w.shape == (80, 1, 251), conv0_w.shape
    conv0_pad = np.zeros((80, 256), dtype=np.float32)
    conv0_pad[:, :251] = conv0_w[:, 0, :]
    conv0_sum = conv0_w[:, 0, :].sum(axis=1).astype(np.float32)

    wav_norm_w = t['sincnet.wav_norm1d.weight'].reshape(1).astype(np.float32)
    wav_norm_b = t['sincnet.wav_norm1d.bias'].reshape(1).astype(np.float32)
    norm0_w = t['sincnet.norm1d.0.weight'].reshape(80).astype(np.float32)
    norm0_b = t['sincnet.norm1d.0.bias'].reshape(80).astype(np.float32)
    conv1_b = t['sincnet.conv1d.1.bias'].reshape(60).astype(np.float32)
    norm1_w = t['sincnet.norm1d.1.weight'].reshape(60).astype(np.float32)
    norm1_b = t['sincnet.norm1d.1.bias'].reshape(60).astype(np.float32)
    conv2_b = t['sincnet.conv1d.2.bias'].reshape(60).astype(np.float32)
    norm2_w = t['sincnet.norm1d.2.weight'].reshape(60).astype(np.float32)
    norm2_b = t['sincnet.norm1d.2.bias'].reshape(60).astype(np.float32)

    # ONNX LSTM initializer names for layers 0..3: (bias, W_ih, W_hh)
    lstm_names = [
        ('onnx::LSTM_783', 'onnx::LSTM_784', 'onnx::LSTM_785', 64),
        ('onnx::LSTM_826', 'onnx::LSTM_827', 'onnx::LSTM_828', 256),
        ('onnx::LSTM_869', 'onnx::LSTM_870', 'onnx::LSTM_871', 256),
        ('onnx::LSTM_912', 'onnx::LSTM_913', 'onnx::LSTM_914', 256),
    ]
    lstm_biases = []
    for b_nm, _, _, _ in lstm_names:
        b = t[b_nm]  # [2, 1024] -> Wb[2,512] + Rb[2,512]
        assert b.shape == (2, 1024), b.shape
        lstm_biases.append((b[:, :512] + b[:, 512:]).astype(np.float32))
    lstm_b_all = np.stack(lstm_biases, axis=0)  # [4, 2, 512]

    lin0_b = t['linear.0.bias'].reshape(128).astype(np.float32)
    lin1_b = t['linear.1.bias'].reshape(128).astype(np.float32)
    cls_b = t['classifier.bias'].reshape(7).astype(np.float32)

    # Build FP32 section
    f32_parts = [
        wav_norm_w, wav_norm_b,
        conv0_pad.ravel(), conv0_sum,
        norm0_w, norm0_b,
        conv1_b, norm1_w, norm1_b,
        conv2_b, norm2_w, norm2_b,
        lstm_b_all.ravel(),
        lin0_b, lin1_b, cls_b,
    ]
    f32_blob = b''.join(p.astype('<f4').tobytes() for p in f32_parts)

    # Heavy Q8 matrices
    # conv1_w: [60, 80, 5] -> transpose to [60, 5, 80] -> [60, 400]
    c1 = np.transpose(t['sincnet.conv1d.1.weight'], (0, 2, 1)).reshape(60, 400)
    # conv2_w: [60, 60, 5] -> transpose to [60, 5, 60] -> [60, 300] padded to 304
    c2 = np.transpose(t['sincnet.conv1d.2.weight'], (0, 2, 1)).reshape(60, 300)

    q8_specs = [
        ('conv1_w', c1, 400),
        ('conv2_w', c2, 304),
    ]
    for li, (_, w_nm, r_nm, ih_pad) in enumerate(lstm_names):
        W = t[w_nm]  # [2, 512, in_dim]
        R = t[r_nm]  # [2, 512, 128]
        for d in range(2):
            q8_specs.append((f'lstm{li}_ih_d{d}', W[d], ih_pad))
            q8_specs.append((f'lstm{li}_hh_d{d}', R[d], 128))

    q8_specs.extend([
        ('lin0_w', t['onnx::MatMul_915'].T.copy(), 256),  # [128, 256]
        ('lin1_w', t['onnx::MatMul_916'].T.copy(), 128),  # [128, 128]
        ('cls_w',  t['onnx::MatMul_917'].T.copy(), 128),  # [7, 128]
    ])

    q8_blobs = []
    for _, mat, cpad in q8_specs:
        sc, q = quantize_rowwise_i8(mat, cpad)
        q8_blobs.append(sc.astype('<f4').tobytes())
        q8_blobs.append(q.tobytes())

    payload = f32_blob + b''.join(q8_blobs)
    total_bytes = 64 + len(payload)
    header = struct.pack('<4I12I', 0x334E5950, 1, 1, total_bytes, *([0] * 12))
    assert len(header) == 64

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    full_bytes = header + payload
    out_bin.write_bytes(full_bytes)
    sha = hashlib.sha256(full_bytes).hexdigest()
    print(f"Packed {out_bin} ({total_bytes:,} bytes = {total_bytes/1048576:.2f} MiB, sha256={sha[:16]}...)")
    print(f"  header=64 B | fp32={len(f32_blob):,} B | q8={len(payload)-len(f32_blob):,} B")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--onnx', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()

    pack_pyannote(args.onnx, args.out)


if __name__ == '__main__':
    main()

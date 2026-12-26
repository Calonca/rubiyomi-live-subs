#!/usr/bin/env python3
"""Pack the official Silero VAD ONNX model (MIT) for the engine ("SV5F" v1).

    python3 pack_silero_vad.py --onnx silero_vad.onnx --out silero_vad_v5_16k.bin

The file is "SV5F", a u32 version (1) and the 16 kHz model's weights as little-endian float32,
in the order of NAMES (engine/src/q3a_vad.c reads them so). "v5" is the network's design; later
Silero releases keep it with newer weights. Only the standard library is needed.
"""
import argparse
import struct
from pathlib import Path

NAMES = ["stft.forward_basis_buffer"]
NAMES += [f"encoder.{i}.reparam_conv.{p}" for i in range(4) for p in ("weight", "bias")]
NAMES += ["decoder.rnn.weight_ih", "decoder.rnn.weight_hh", "decoder.rnn.bias_ih", "decoder.rnn.bias_hh",
          "decoder.decoder.2.weight", "decoder.decoder.2.bias"]
N_FLOATS = 309633


def varint(b, p):
    r = s = 0
    while True:
        c = b[p]
        p += 1
        r |= (c & 127) << s
        if c < 128:
            return r, p
        s += 7


def fields(b):
    """The (number, value) fields of a protobuf message."""
    p = 0
    while p < len(b):
        key, p = varint(b, p)
        wire = key & 7
        if wire == 0:
            v, p = varint(b, p)
        elif wire == 1:
            v, p = b[p:p + 8], p + 8
        elif wire == 5:
            v, p = b[p:p + 4], p + 4
        else:
            n, p = varint(b, p)
            v, p = b[p:p + n], p + n
        yield key >> 3, v


def get(b, number):
    return [v for f, v in fields(b) if f == number]


def tensors(graph, out):
    """Every float tensor below a graph: initializers and Constant nodes, by their last name part."""
    def add(name, t):
        # dims 1, data_type 2 (1 = float), float_data 4, raw_data 9
        if get(t, 2) == [1]:
            out[name.rsplit("/", 1)[-1].rsplit("__", 1)[-1]] = b"".join(get(t, 9) or get(t, 4))

    for t in get(graph, 5):
        add(get(t, 8)[0].decode(), t)
    for node in get(graph, 1):
        for attr in get(node, 5):
            for t in get(attr, 5):
                add(get(node, 2)[0].decode(), t)


def branch_16k(model):
    """The 16 kHz half of the model (its first If node's then-branch)."""
    graph = get(model, 7)[0]
    for node in get(graph, 1):
        for attr in get(node, 5):
            if get(attr, 1) == [b"then_branch"]:
                return get(attr, 6)[0]
    raise SystemExit("no 16 kHz branch in this model")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    found = {}
    tensors(branch_16k(args.onnx.read_bytes()), found)
    data = b"".join(found[n] for n in NAMES)
    assert len(data) == N_FLOATS * 4, f"{len(data) // 4} weights, not {N_FLOATS}: another Silero design?"
    data = b"SV5F" + struct.pack("<I", 1) + data
    args.out.write_bytes(data)
    print(f"{args.out}: {len(data)} bytes")


if __name__ == "__main__":
    main()

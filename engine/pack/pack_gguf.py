#!/usr/bin/env python3
"""Writes our 4-bit Cohere Transcribe 2 Nano as one GGUF file. GGUF.md explains it with numbers.

    curl -L -r 0-2097151 -o head.bin \\
        https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/resolve/e964315c3683c5c767418452ccce0819f455ac11/cohere-transcribe-2.0-nano-Q4_K_M.gguf
    python3 pack_gguf.py ORIGINAL ENGINE head.bin OUT.gguf

ORIGINAL  folder with Cohere's model.safetensors and tokenizer.json
ENGINE    folder cohere-nano-q4f made by pack_web_cohere.py: the weights, already quantized
head.bin  the first 2 MiB of the file that the transcribe.cpp project publishes

A GGUF file is: a short header, the metadata (settings and tokenizer), a list of the weights,
and then the weights' numbers. GGUF fixes how these are written, not what the weights are
called: every program expects its own names. We follow transcribe.cpp
(https://github.com/handy-computer/transcribe.cpp, MIT), so that program opens the file.

Our metadata is not written from scratch: it is a copy of transcribe.cpp's own, out of
head.bin, with one value changed. That program reads about 100 settings from it.

Needs numpy, torch and safetensors, and about 2 GB of memory.
"""
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

HEAD_SHA256 = '1b7603b54f092fc4996f61486272733017b96c695dcf47cc1b7034dff95b9a13'

# How the numbers of a weight can be stored: GGUF's number for the kind, how many weights make
# one block, and the bytes of a block.
F32 = (0, 1, 4)     # ordinary 32-bit numbers
BF16 = (30, 1, 2)   # the upper half of a 32-bit number; Cohere publishes the model like this
Q4_1 = (3, 32, 20)  # 32 weights: a scale, an offset (16 bits each), then 4 bits per weight
Q8_0 = (8, 32, 34)  # 32 weights: a scale (16 bits), then 8 bits per weight
FILE_TYPE_MOSTLY_Q4_1 = 3


# ---------------- Step 1: the metadata ----------------

def read_metadata(head):
    """The number of settings, where each value lies in head, and the values that are lists of texts."""
    # "GGUF", version, number of weights, number of settings. All numbers are little-endian.
    magic, version, _, count = struct.unpack_from('<4sIQQ', head, 0)
    assert magic == b'GGUF' and version == 3
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    at = 24

    def text():  # its length, then its bytes
        nonlocal at
        n = struct.unpack_from('<Q', head, at)[0]
        at += 8 + n
        return head[at - n:at].decode()

    places, lists = {}, {}
    for _ in range(count):
        # A setting is its name, the kind of its value, and the value.
        name = text()
        kind = struct.unpack_from('<I', head, at)[0]
        at += 4
        places[name] = at
        if kind == 8:
            text()
        elif kind == 9:  # a list: the kind of its values, how many, the values
            of, n = struct.unpack_from('<IQ', head, at)
            at += 12
            if of == 8:
                lists[name] = [text() for _ in range(n)]
            else:
                at += n * sizes[of]
        else:
            at += sizes[kind]
    return count, at, places, lists


def make_metadata(head, original):
    assert hashlib.sha256(head).hexdigest() == HEAD_SHA256, 'head.bin is not the file named above'
    count, end, places, lists = read_metadata(head)
    # The numbers our model produces mean nothing without the right list of tokens: compare it
    # with Cohere's.
    vocab = json.loads((original / 'tokenizer.json').read_text())['model']['vocab']
    assert lists['tokenizer.ggml.tokens'] == sorted(vocab, key=vocab.get)
    # The one difference between their file and ours: the kind of most weights.
    metadata = bytearray(head[24:end])
    struct.pack_into('<I', metadata, places['general.file_type'] - 24, FILE_TYPE_MOSTLY_Q4_1)
    return count, bytes(metadata)


# ---------------- Step 2: the names ----------------

def original_names():
    """Cohere's name of every weight and its name in the file, for the weights copied unchanged."""
    names = {}

    def add(theirs, ours, parts=('weight', 'bias')):
        for p in parts:
            names[f'{theirs}.{p}'] = f'{ours}.{p}'

    weight = ('weight',)
    for i in (0, 2, 3, 5, 6):
        add(f'encoder.pre_encode.conv.{i}', f'enc.pre_encode.conv.{i}')
    add('encoder.pre_encode.out', 'enc.pre_encode.out', ('bias',))
    for i in range(24):
        a, b = f'encoder.layers.{i}', f'enc.blocks.{i}'
        for n in '12':
            add(f'{a}.norm_feed_forward{n}', f'{b}.norm_ff{n}', weight)
            for p in ('gate_proj', 'up_proj', 'down_proj'):
                add(f'{a}.feed_forward{n}.{p}', f'{b}.ff{n}.{p}', ('bias',))
        add(f'{a}.norm_self_att', f'{b}.norm_attn', weight)
        add(f'{a}.self_attn.linear_out', f'{b}.attn.linear_out', ('bias',))
        add(f'{a}.self_attn.q_norm', f'{b}.attn.q_norm', weight)
        add(f'{a}.self_attn.k_norm', f'{b}.attn.k_norm', weight)
        add(f'{a}.norm_conv', f'{b}.norm_conv', weight)
        add(f'{a}.conv.pointwise_conv1', f'{b}.conv.pointwise1', ('bias',))
        add(f'{a}.conv.depthwise_conv', f'{b}.conv.depthwise')
        # Our engine has these four worked into the convolution above; other programs expect
        # them as they are.
        add(f'{a}.conv.batch_norm', f'{b}.conv.bn', ('weight', 'bias', 'running_mean', 'running_var'))
        add(f'{a}.conv.pointwise_conv2', f'{b}.conv.pointwise2', ('bias',))
    add('encoder.final_norm', 'enc.final_norm', weight)
    for i in range(4):
        a, b = f'transf_decoder._decoder.layers.{i}', f'dec.blocks.{i}'
        add(f'{a}.self_norm', f'{b}.norm_self', weight)
        add(f'{a}.self_attention.q_norm', f'{b}.self_attn.q_norm', weight)
        add(f'{a}.self_attention.k_norm', f'{b}.self_attn.k_norm', weight)
        add(f'{a}.cross_norm', f'{b}.norm_cross', weight)
        add(f'{a}.cross_attention.q_norm', f'{b}.cross_attn.q_norm', weight)
        add(f'{a}.cross_attention.k_norm', f'{b}.cross_attn.k_norm', weight)
        add(f'{a}.ffn_norm', f'{b}.norm_ff', weight)
    add('transf_decoder._decoder.final_norm', 'dec.final_norm', weight)
    return names


def matrix_names():
    """Of a quantized matrix in the file: its name there, and Cohere's name for it."""
    for i in range(24):
        a, b = f'encoder.layers.{i}', f'enc.blocks.{i}'
        for n in '12':
            for p in ('gate_proj', 'up_proj', 'down_proj'):
                yield f'{b}.ff{n}.{p}.weight', f'{a}.feed_forward{n}.{p}.weight'
        for p in ('q', 'k', 'v', 'out'):
            yield f'{b}.attn.linear_{p}.weight', f'{a}.self_attn.linear_{p}.weight'
        for n in '12':
            yield f'{b}.conv.pointwise{n}.weight', f'{a}.conv.pointwise_conv{n}.weight'
    for i in range(4):
        a, b = f'transf_decoder._decoder.layers.{i}', f'dec.blocks.{i}'
        for ours, theirs in (('self_attn', 'self_attention'), ('cross_attn', 'cross_attention')):
            for p, q in (('q', 'q_proj'), ('k', 'k_proj'), ('v', 'v_proj'), ('out', 'o_proj')):
                yield f'{b}.{ours}.{p}.weight', f'{a}.{theirs}.{q}.weight'
        for p in ('gate_proj', 'up_proj', 'down_proj'):
            yield f'{b}.ffn.{p}.weight', f'{a}.ffn.{p}.weight'


def timing_names():
    """The two small networks that find the times of words. transcribe.cpp needs them, we do not."""
    names = {f'aux_ctc.heads.8.net.1.{p}': f'ts.ctc.{p}' for p in ('weight', 'bias')}
    a, b = 'aux_ctc.boundary_head', 'ts.boundary'
    for p in ('weight', 'bias'):
        names[f'{a}.enc_proj.{p}'] = f'{b}.enc_proj.{p}'
    names[f'{a}.sub'] = f'{b}.subframe_emb'
    for p in ('weight', 'bias'):
        names[f'{a}.mel_proj.{p}'] = f'{b}.mel_proj.{p}'
    for i in range(4):
        for part in ('norm', 'conv', 'pw'):
            for p in ('weight', 'bias'):
                names[f'{a}.blocks.{i}.{part}.{p}'] = f'{b}.blocks.{i}.{part}.{p}'
    for p in ('weight', 'bias'):
        names[f'{a}.out.{p}'] = f'{b}.classifier.{p}'
    return names


def parts_of(name):
    """The names in the file that one matrix of our engine is made of, and the rows of each.

    Our engine keeps matrices that are used together in one piece, one below the other. In the
    file every matrix has its own name.
    """
    if name == 'mm_proj.w':
        return [('enc_dec_proj', 1024)]
    if name == 'embed.w':
        return [('dec.embed.token', 16384)]
    side, layer, what, _ = name.split('.')
    parts = {
        'enc': {
            'ff1_gu': [('ff1.gate_proj', 2304), ('ff1.up_proj', 2304)], 'ff1_down': [('ff1.down_proj', 768)],
            'ff2_gu': [('ff2.gate_proj', 2304), ('ff2.up_proj', 2304)], 'ff2_down': [('ff2.down_proj', 768)],
            'attn_qkv': [('attn.linear_q', 768), ('attn.linear_k', 768), ('attn.linear_v', 768)],
            'attn_o': [('attn.linear_out', 768)],
            'conv_pw1': [('conv.pointwise1', 1536)], 'conv_pw2': [('conv.pointwise2', 768)],
        },
        'dec': {
            'self_qkv': [('self_attn.q', 1024), ('self_attn.k', 512), ('self_attn.v', 512)],
            'self_o': [('self_attn.out', 1024)],
            'cross_kv': [('cross_attn.k', 1024), ('cross_attn.v', 1024)],
            'cross_q': [('cross_attn.q', 1024)], 'cross_o': [('cross_attn.out', 1024)],
            'mlp_gu': [('ffn.gate_proj', 3072), ('ffn.up_proj', 3072)], 'mlp_down': [('ffn.down_proj', 1024)],
        },
    }[side][what]
    return [(f'{side}.blocks.{layer}.{part}', rows) for part, rows in parts]


# ---------------- Step 3: the quantized numbers ----------------

def to_q4_1(ours, rows):
    """Our 4-bit groups of 64 weights as Q4_1 groups of 32. Nothing is rounded again.

    Both say: weight = scale * q + offset, with q from 0 to 15. So each of our groups becomes
    two of theirs with the same scale and offset; only the order of the bytes differs. The
    price is that scale and offset are there twice: 5 bits per weight instead of 4.5.
    """
    # Ours: 256 weights are 4 scales, 4 offsets, then 128 bytes with two values each.
    ours = ours.reshape(rows, -1, 144)
    count = ours.shape[1]
    scale_offset = ours[:, :, :16].copy().view(np.uint16).reshape(rows, count, 2, 4)
    two_values = ours[:, :, 16:].reshape(rows, count, 8, 16)
    q = np.empty((rows, count, 8, 32), np.uint8)
    q[..., 0::2] = two_values & 15  # the first weight of a byte is in its lower half
    q[..., 1::2] = two_values >> 4

    # Theirs: scale, offset, 16 bytes. Byte i holds weight i below and weight i + 16 above.
    out = np.empty((rows, count, 8, 20), np.uint8)
    pairs = scale_offset.transpose(0, 1, 3, 2)  # scale and offset of a group side by side
    out[..., :4] = np.repeat(pairs, 2, axis=2).copy().view(np.uint8).reshape(rows, count, 8, 4)
    out[..., 4:] = q[..., :16] | (q[..., 16:] << 4)
    return out.reshape(rows, -1)


def to_q8_0(ours, rows):
    """Our 8-bit groups are Q8_0 already; ours has 8 scales and then 256 weights, theirs takes turns."""
    ours = ours.reshape(rows, -1, 272)
    out = np.empty((rows, ours.shape[1], 8, 34), np.uint8)
    out[..., :2] = ours[:, :, :16].reshape(rows, -1, 8, 2)
    out[..., 2:] = ours[:, :, 16:].reshape(rows, -1, 8, 32)
    return out.reshape(rows, -1)


# ---------------- Step 4: collect the weights in the order of the file ----------------

def collect(original, engine):
    """(name, kind, numbers) of every weight.

    The order is free, because the list of weights says where each one is. We put first what
    our extension reads, in the order it needs it, and last what it does not read. It can then
    download from the front and stop early.
    """
    source = safe_open(str(original / 'model.safetensors'), framework='pt')
    manifest = json.loads((engine / 'manifest.json').read_text())
    shards = [np.fromfile(engine / s['file'], np.uint8) for s in manifest['shards']]

    def unchanged(name):
        a = source.get_tensor(name).float().numpy()
        # A convolution over one step is a plain matrix; transcribe.cpp wants it without the 1.
        return a[..., 0] if a.ndim == 3 and a.shape[-1] == 1 else a

    # Small weights save little space when quantized but cost accuracy, so they stay 32-bit.
    for theirs, name in original_names().items():
        yield name, F32, unchanged(theirs)

    # Two tables for the spectrogram that the model hears instead of the sound itself. The
    # first is in the engine's meta.bin (its place and size are in the header there).
    meta = (engine / manifest['meta']['file']).read_bytes()
    at, size = struct.unpack_from('<II', meta, 24)
    yield 'frontend.mel_filterbank', F32, np.frombuffer(meta, np.float32, size // 4, at).reshape(128, 257)
    yield 'frontend.window', F32, torch.hann_window(400, periodic=False).float().numpy()

    # Our engine has the columns of this matrix in another order. Its groups of 32 hold other
    # weights than Q8_0 groups would, so they cannot be copied: the original goes in.
    a = source.get_tensor('encoder.pre_encode.out.weight')
    yield 'enc.pre_encode.out.weight', BF16, a.view(torch.uint16).numpy()

    for t in manifest['tensors']:
        if t['dtype'] == 'f32' or t['name'] == 'sub.lin.w':
            continue  # both done above
        ours = shards[t['shard']][t['offset']:t['offset'] + t['nbytes']]
        kind, convert = (Q4_1, to_q4_1) if t['dtype'] == 'q4f' else (Q8_0, to_q8_0)
        matrix = convert(ours, t['shape'][0])
        for name, rows in parts_of(t['name']):
            yield f'{name}.weight', kind, matrix[:rows]
            matrix = matrix[rows:]

    # transcribe.cpp keeps these in full: rounding them moves the times of words.
    for theirs, name in timing_names().items():
        yield name, F32, unchanged(theirs)


# ---------------- Step 5: write the file ----------------

def padded(size):
    """The next multiple of 32. Every weight starts at one, so that a program can use the file
    straight from the disk: processors read fastest from such addresses."""
    return (size + 31) & ~31


def write(path, setting_count, metadata, weights):
    # The list of weights comes before their numbers, so first find out where each will be.
    listing = b''
    at = 0
    for name, (kind, block, block_bytes), a in weights:
        shape = list(a.shape)
        if block > 1:  # here a row is bytes; the list wants the number of weights
            shape[-1] = shape[-1] // block_bytes * block
        listing += struct.pack('<Q', len(name)) + name.encode()
        listing += struct.pack('<I', len(shape))
        listing += b''.join(struct.pack('<Q', n) for n in reversed(shape))  # GGUF: the row length first
        listing += struct.pack('<IQ', kind, at)  # counted from where the numbers begin
        at = padded(at + a.nbytes)

    head = struct.pack('<4sIQQ', b'GGUF', 3, len(weights), setting_count) + metadata + listing
    with open(path, 'wb') as f:
        f.write(head.ljust(padded(len(head)), b'\0'))
        for _, _, a in weights:
            f.write(a.tobytes().ljust(padded(a.nbytes), b'\0'))


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    original, engine, head, out = map(Path, sys.argv[1:])
    count, metadata = make_metadata(head.read_bytes(), original)
    write(out, count, metadata, list(collect(original, engine)))
    with open(out, 'rb') as f:
        print(hashlib.file_digest(f, 'sha256').hexdigest(), out, out.stat().st_size, 'bytes')


if __name__ == '__main__':
    main()

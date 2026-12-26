#!/usr/bin/env python3
"""Looks into a GGUF file. Needs only Python; the last form needs what pack_gguf.py needs.

    python3 show_gguf.py FILE                      the settings and the list of weights
    python3 show_gguf.py FILE WEIGHT               the first 64 numbers of a Q4_1 weight, by hand
    python3 show_gguf.py FILE WEIGHT ORIGINAL      the same next to the original (model.safetensors)
"""
import json
import struct
import sys

KINDS = {0: ('F32', 1, 4), 1: ('F16', 1, 2), 3: ('Q4_1', 32, 20), 8: ('Q8_0', 32, 34), 12: ('Q4_K', 256, 144),
         14: ('Q6_K', 256, 210), 17: ('Q5_K', 256, 176), 30: ('BF16', 1, 2)}
NUMBERS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}


def read(f):
    """The settings and, for each weight, its shape, kind, place in the file and size in bytes."""
    def number(code):
        return struct.unpack('<' + code, f.read(struct.calcsize('<' + code)))[0]

    def text():
        return f.read(number('Q')).decode()

    def value(kind):
        if kind == 8:
            return text()
        if kind == 9:
            of, n = number('I'), number('Q')
            return [value(of) for _ in range(n)]
        return number(NUMBERS[kind])

    assert f.read(4) == b'GGUF' and number('I') == 3, 'not a GGUF version 3 file'
    weight_count, setting_count = number('Q'), number('Q')
    settings = {}
    for _ in range(setting_count):
        name = text()
        settings[name] = value(number('I'))
    weights = {}
    for _ in range(weight_count):
        name = text()
        shape = [number('Q') for _ in range(number('I'))]
        kind, at = number('I'), number('Q')
        n = 1
        for s in shape:
            n *= s
        _, block, size = KINDS[kind]
        weights[name] = dict(shape=shape, kind=kind, at=at, bytes=n // block * size)
    start = (f.tell() + 31) & ~31
    for w in weights.values():
        w['at'] += start
    return settings, weights


def half(two_bytes):
    return struct.unpack('<e', two_bytes)[0]


def original_numbers(path, name):
    """The first 64 numbers of a matrix of the original, which stores them as BF16."""
    sys.path.insert(0, __file__.rsplit('/', 1)[0] if '/' in __file__ else '.')
    import pack_gguf
    ours = dict(pack_gguf.matrix_names())[name]
    with open(path, 'rb') as f:
        size = struct.unpack('<Q', f.read(8))[0]
        f.seek(8 + size + json.loads(f.read(size))[ours]['data_offsets'][0])
        return [struct.unpack('<f', b'\0\0' + f.read(2))[0] for _ in range(64)]


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    with open(sys.argv[1], 'rb') as f:
        settings, weights = read(f)
        if len(sys.argv) == 2:
            for name, v in settings.items():
                print(f'{name} = ' + (f'{len(v)} values, first {v[:3]}' if isinstance(v, list) else str(v)[:100]))
            for name, w in weights.items():
                print(f"{w['at']:>10} {w['bytes']:>9} bytes  {KINDS[w['kind']][0]:5} {' x '.join(map(str, w['shape'])):14} {name}")
            return
        w = weights[sys.argv[2]]
        assert w['kind'] == 3, 'only for Q4_1 weights'
        original = original_numbers(sys.argv[3], sys.argv[2]) if len(sys.argv) > 3 else None
        print(f"{sys.argv[2]} starts at byte {w['at']}")
        for block in range(2):
            f.seek(w['at'] + 20 * block)
            b = f.read(20)
            scale, offset = half(b[:2]), half(b[2:4])
            q = [x & 15 for x in b[4:]] + [x >> 4 for x in b[4:]]
            print(f'\nblock {block + 1}: {b.hex(" ")}\n  scale {scale!r}, offset {offset!r}\n  4-bit values {q}')
            for i in range(32):
                was = f'original {original[block * 32 + i]:+.6f}  ' if original else ''
                print(f'  weight {block * 32 + i:2}  {was}{q[i]:2} x scale + offset = {scale * q[i] + offset:+.6f}')


if __name__ == '__main__':
    main()

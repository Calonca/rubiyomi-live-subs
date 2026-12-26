#!/usr/bin/env python3
"""Writes extension/model.json: what the extension must know to read our GGUF.

    python3 make_model_json.py ENGINE FILE.gguf extension/model.json

It is the manifest of the engine files (web_format.md) that extension/gguf.js makes from the
GGUF, so their checksums, plus the name and size of the GGUF, the checksum of its head (all
that lies before the first matrix), and how much is downloaded for each engine file.
"""
import hashlib
import json
import sys
from pathlib import Path

import show_gguf

engine, gguf, out = map(Path, sys.argv[1:])
manifest = json.loads((engine / 'manifest.json').read_text())
with open(gguf, 'rb') as f:
    _, weights = show_gguf.read(f)
    # The matrices lie in the order of the engine files, the word-timing heads after them.
    matrices = [w for name, w in weights.items() if w['kind'] != 0]
    head = matrices[0]['at']
    f.seek(0)
    head_sha256 = hashlib.sha256(f.read(head)).hexdigest()
    f.seek(0)
    sha256 = hashlib.file_digest(f, 'sha256').hexdigest()

manifest['gguf'] = {'file': gguf.name, 'bytes': gguf.stat().st_size, 'sha256': sha256, 'head_bytes': head, 'head_sha256': head_sha256}
manifest['meta']['download'] = head
at = 0
for i, shard in enumerate(manifest['shards']):
    rows = sum(t['shape'][0] for t in manifest['tensors'] if t['shard'] == i and t['dtype'] != 'f32')
    first = at
    while rows:
        rows -= matrices[at]['shape'][1]
        at += 1
    last = matrices[at - 1]
    shard['download'] = last['at'] + last['bytes'] - matrices[first]['at']
assert at == len(matrices)
out.write_text(json.dumps(manifest, separators=(',', ':')) + '\n')

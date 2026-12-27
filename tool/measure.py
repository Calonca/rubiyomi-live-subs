#!/usr/bin/env python3
"""How many characters the captions get wrong, on the recordings of tool/fleurs.py.

    python3 tool/measure.py run [MODE ...]   needs a GPU; a headless Chrome of its own, muted
    python3 tool/measure.py original         the original model (needs torch and transformers)
    python3 tool/measure.py show

Modes: whole (our small model, 35 s pieces cut as the original's own code cuts them), live,
ahead (look-ahead, on the encoded audio). They run the extension's own code; build it first
(tool/build.sh). MODEL_DIR is a folder with the model's GGUF. Results are kept in
~/.cache/rubiyomi-live-subs/fleurs/results.json, about 3 GB of memory is needed.
"""
import base64
import http.server
import json
import os
import struct
import sys
import threading
import time
import unicodedata
import wave

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from headless import CDPClient, HeadlessChrome, send_file  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.expanduser('~/.cache/rubiyomi-live-subs/fleurs')
MODEL_DIR = os.path.expanduser(os.environ.get('MODEL_DIR', '~/.cache/rubiyomi-live-subs/model'))
ORIGINAL = 'CohereLabs/cohere-transcribe-2.0-nano'
REVISION = 'd99838e261282b5198596c33d7a106ca66230ff0'
OUT = os.path.join(DIR, 'results.json')
MODES = ('whole', 'live', 'ahead')


def norm(s):
    """What is compared: no spaces, punctuation or symbols, full-width letters and digits as
    half-width, small letters. A number written another way (3 or 三) still counts as wrong."""
    s = unicodedata.normalize('NFKC', s).lower()
    return ''.join(ch for ch in s if unicodedata.category(ch)[0] not in 'ZPSC' or ch == 'ー')


def edits(a, b):
    """Characters to insert, delete or replace to turn b into a."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def opus_frames(path):
    """The packets of an Ogg Opus file as ahead_tap.js hands them over (time in s, base64)."""
    d = open(path, 'rb').read()
    packets, part, p = [], b'', 0
    while p < len(d):
        n = d[p + 26]
        lens = d[p + 27:p + 27 + n]
        p += 27 + n
        for k in lens:
            part += d[p:p + k]
            p += k
            if k < 255:
                packets.append(part)
                part = b''
    head = packets[0]
    skip = struct.unpack('<H', head[10:12])[0] / 48000
    return {'codec': 'opus', 'sampleRate': 48000, 'channels': head[9], 'description': base64.b64encode(head).decode(),
            'frames': [[max(0, i * 0.02 - skip), base64.b64encode(x).decode()] for i, x in enumerate(packets[2:])]}


def serve():
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            path, _, q = self.path.partition('?')
            roots = {'ext': os.path.join(ROOT, 'extension'), 'models': MODEL_DIR, 'clips': os.path.join(DIR, 'clips')}
            top, _, rel = path.lstrip('/').partition('/')
            f = os.path.join(ROOT, 'tool', 'measure.html') if path == '/' else os.path.join(roots.get(top, '/nonexistent'), rel)
            if f.endswith('.frames'):
                data = json.dumps(opus_frames(f[:-7] + '.ogg')).encode()
            elif not os.path.isfile(f) or '..' in rel:
                self.send_error(404)
                return
            elif q == 'pcm':
                with wave.open(f) as w:
                    data = w.readframes(w.getnframes())
            else:
                data = None
            kind = {'.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json'}.get(os.path.splitext(f)[1], 'application/octet-stream')
            if data is None:
                send_file(self, f, kind)
                return
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv.server_address[1]


def load():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


def save(mode, name, text, seconds):
    res = load()
    res.setdefault(mode, {})[name] = {'text': text, 'seconds': round(seconds, 1)}
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(mode, name, round(seconds, 1), 's', flush=True)


def run(clips, modes):
    port = serve()
    chrome = HeadlessChrome(gpu=True)
    try:
        page = next(t for t in chrome.list_targets() if t['type'] == 'page')
        b = CDPClient(page['webSocketDebuggerUrl'], timeout=900)
        b.call('Page.navigate', {'url': f'http://127.0.0.1:{port}/'})
        t0 = time.time()
        while not b.evaluate('window.ready === true'):
            assert time.time() - t0 < 20, 'the page did not load'
            time.sleep(0.2)
        info = b.evaluate("init({ lang: 'ja' })")
        print(info)
        assert info['diar'] and info['ctc'], 'models are missing from extension/models (tool/build.sh files)'
        for mode in modes:
            for c in clips:
                r = b.evaluate(f"run({json.dumps(c['name'])}, {json.dumps(mode)})")
                assert not r.get('err'), r['err']
                save(mode, c['name'], ''.join(x['text'] for x in r['lines']), r['ms'] / 1000)
    finally:
        chrome.close()


def original(clips):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    proc = AutoProcessor.from_pretrained(ORIGINAL, revision=REVISION)
    proc.feature_extractor.dither = 0.0
    model = AutoModelForSpeechSeq2Seq.from_pretrained(ORIGINAL, revision=REVISION, dtype=torch.float32).eval()
    for c in clips:
        with wave.open(os.path.join(DIR, 'clips', c['name'] + '.wav')) as w:
            pcm = torch.frombuffer(bytearray(w.readframes(w.getnframes())), dtype=torch.int16).float().numpy() / 32768
        t = time.time()
        with torch.inference_mode():
            i = proc.apply_transcription_request(pcm, language='ja', transcript_mode='verbatim')
            text = proc.decode(model.generate(**i), skip_special_tokens=True, audio_chunk_index=i['audio_chunk_index'])[0]
        save('original', c['name'], text, time.time() - t)


def show(clips):
    refs = {c['name']: norm(c['ref']) for c in clips}
    print(f"{len(clips)} recordings, {sum(c['sec'] for c in clips) / 60:.1f} minutes, {sum(map(len, refs.values()))} characters")
    res = load()
    for mode in ('original', *MODES):
        by = res.get(mode, {})
        if len(by) < len(refs):
            print(f'{mode:9} not measured on all recordings ({len(by)}/{len(refs)})')
            continue
        wrong = {n: edits(refs[n], norm(by[n]['text'])) for n in refs}
        rates = sorted(100 * wrong[n] / len(refs[n]) for n in refs)
        e, n = sum(wrong.values()), sum(map(len, refs.values()))
        print(f'{mode:9} {e:5} wrong, {100 * e / n:5.2f}%   per recording {rates[0]:.1f} to {rates[-1]:.1f}%')


if __name__ == '__main__':
    what, *rest = sys.argv[1:] or ['show']
    recordings = json.load(open(os.path.join(DIR, 'clips.json'), encoding='utf-8'))
    if what == 'run':
        run(recordings, rest or MODES)
    elif what == 'original':
        original(recordings)
    else:
        show(recordings)

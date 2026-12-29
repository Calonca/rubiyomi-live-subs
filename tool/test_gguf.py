#!/usr/bin/env python3
"""Headless check of the model download (extension/model_cache.js and gguf.js), without a graphics card.

A small web server plays the model's page. Tested: the engine files made from the GGUF have
the right checksums, the word-timing heads at its end are not downloaded, and no other file of
the page is asked for; a second start downloads nothing; after a damaged download only what is
missing is loaded again; a wrong or missing file gives an error; import from a local folder.

    python3 tool/test_gguf.py
MODEL_DIR is a folder with the model's GGUF (default ~/.cache/rubiyomi-live-subs/model).
"""

import http.server
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from headless import CDPClient, HeadlessChrome, send_file  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.expanduser(os.environ.get('MODEL_DIR', '~/.cache/rubiyomi-live-subs/model'))
MODEL = json.load(open(os.path.join(ROOT, 'extension', 'model.json')))
NAME = MODEL['gguf']['file']
GGUF = os.path.join(MODEL_DIR, NAME)
WANTED = MODEL['meta']['download'] + sum(s['download'] for s in MODEL['shards'])

PAGE = """<!doctype html><meta charset="utf-8"><script type="module">
import { ModelCache, sha256Hex, DEFAULT_MODEL_ID as id } from '/ext/model_cache.js';
const cache = new ModelCache();
const tried = (p) => p.then((m) => ({ ok: true, fromCache: m.fromCache }), (e) => ({ error: e.message }));
window.clear = () => cache.clearAllCache();
window.download = (page) => tried(cache.ensureModel(id, { baseUrl: location.origin + page }));
window.sums = async () => Object.fromEntries(await Promise.all([...Array(5).keys()].map((i) => `shard_0${i}.bin`).concat('meta.bin')
  .map(async (n) => [n, await cache._readFile(id, n).then((b) => b && sha256Hex(b))])));
window.importFrom = async (page) => {
  const file = new File([await (await fetch(`${page}/%s`)).blob()], '%s');
  return tried(cache.importLocalFolder(id, [file]));
};
window.ready = true;
</script>""" % (NAME, NAME)

sent = []  # bytes of every answered request for the GGUF
others = []  # requests for anything else on the page


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        _, top, *rest = self.path.split('/')
        if not top:
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            self.wfile.write(PAGE.encode())
        elif top == 'ext' and '..' not in rest:
            f = os.path.join(ROOT, 'extension', *rest)
            send_file(self, f, 'text/javascript' if f.endswith('.js') else 'application/json')
        elif top == 'missing' or rest != [NAME]:
            if rest != [NAME] and top != 'favicon.ico':
                others.append(self.path)
            self.send_error(404)
        else:
            write = self.wfile.write
            start = int(self.headers.get('Range', 'bytes=0-').split('=')[1].split('-')[0])
            at = [start - 1]  # the header lines go out in one write first

            def counted(data):
                if at[0] < start:
                    at[0] = start
                    return write(data)
                sent.append(len(data))
                place = 150_000_000 if top == 'damaged' else 1000 if top == 'other' else -1
                if at[0] <= place < at[0] + len(data):
                    data = bytearray(data)
                    data[place - at[0]] ^= 1
                at[0] += len(data)
                return write(data)

            self.wfile.write = counted
            send_file(self, GGUF)


def main():
    assert os.path.exists(GGUF), f'{GGUF} is missing (engine/pack/build_model.sh, or MODEL_DIR)'
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    chrome = HeadlessChrome()
    try:
        page = next(t for t in chrome.list_targets() if t['type'] == 'page')
        b = CDPClient(page['webSocketDebuggerUrl'], timeout=120)
        b.call('Page.navigate', {'url': f'http://127.0.0.1:{srv.server_address[1]}/'})
        t0 = time.time()
        while not b.evaluate('window.ready === true'):
            assert time.time() - t0 < 20, 'the page did not load'
            time.sleep(0.1)

        def run(expression):
            sent.clear()
            result = b.evaluate(expression)
            print(expression, result, f'{sum(sent):,} bytes sent')
            return result

        right = {s['file']: s['sha256'] for s in [*MODEL['shards'], MODEL['meta']]}
        assert run("download('/good')") == {'ok': True, 'fromCache': False}
        assert sum(sent) == WANTED < MODEL['gguf']['bytes'] - 50_000_000
        assert b.evaluate('sums()') == right
        assert run("download('/good')") == {'ok': True, 'fromCache': True} and not sent

        b.evaluate('clear()')
        assert 'SHA-256 mismatch for shard_02.bin' in run("download('/damaged')")['error']
        t0 = time.time()
        while sum(sent) < WANTED:  # the other parts go on by themselves
            assert time.time() - t0 < 60, sum(sent)
            time.sleep(0.1)
        time.sleep(3)  # checked and stored
        assert run("download('/good')")['ok']
        assert sum(sent) == MODEL['meta']['download'] + MODEL['shards'][2]['download']
        assert b.evaluate('sums()') == right

        b.evaluate('clear()')
        assert 'not the version' in run("download('/other')")['error']
        assert 'HTTP 404' in run("download('/missing')")['error']

        assert run("importFrom('/good')")['ok']
        assert b.evaluate('sums()') == right
        b.evaluate('clear()')
        assert 'SHA-256 mismatch' in run("importFrom('/damaged')")['error']
        assert b.evaluate("download('/missing')").get('error'), 'a damaged import must not count as a model'
        assert not others, others
        print('ok')
    finally:
        chrome.close()
        srv.shutdown()


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Puts the website together: site/ and the parts of the built extension it runs, in dist/site.

    python3 tool/make_site.py            builds dist/site
    python3 tool/make_site.py --serve    builds it, then serves it to this computer only, as GitHub Pages will

The extension has to be built first (tool/build.sh engine files is enough).
"""
import functools
import http.server
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'dist', 'site')
PATH = '/rubiyomi-live-subs/'  # the page's folder at calonca.github.io
PORT = 8790

# What the page needs of the extension: the speech engine, without the dictionary, the services and the popup.
ENGINE = ['ahead.js', 'engine_bridge.js', 'gguf.js', 'model.json', 'model_cache.js', 'pcm-worklet.js', 'problems.js', 'models', 'vendor/wasm', 'vendor/wgsl']
OTHER = {
    'extension/icons/logo.svg': 'logo.svg',
    'LICENSE': 'LICENSE.txt',
    'THIRD_PARTY_NOTICES.txt': 'THIRD_PARTY_NOTICES.txt',
    'licences/Apache-2.0.txt': 'licences/Apache-2.0.txt',
    'licences/OFL-1.1.txt': 'licences/OFL-1.1.txt',
}


def copy(src, to):
    to = os.path.join(OUT, to)
    os.makedirs(os.path.dirname(to), exist_ok=True)
    (shutil.copytree if os.path.isdir(src) else shutil.copyfile)(src, to)


def build():
    if not os.path.exists(os.path.join(ROOT, 'extension/vendor/wasm/asr_wasm.wasm')):
        sys.exit('The extension is not built: run tool/build.sh engine files')
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(os.path.join(ROOT, 'site'), OUT)
    for name in ENGINE:
        copy(os.path.join(ROOT, 'extension', name), os.path.join('engine', name))
    for name, to in OTHER.items():
        copy(os.path.join(ROOT, name), to)
    sizes = [os.path.getsize(os.path.join(d, f)) for d, _, files in os.walk(OUT) for f in files]
    print(f'{OUT}: {len(sizes)} files, {sum(sizes) / 1e6:.1f} MB, the largest {max(sizes) / 1e6:.1f} MB')


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, '.js': 'text/javascript', '.wasm': 'application/wasm'}

    def translate_path(self, path):
        if not path.startswith(PATH):
            return os.path.join(OUT, 'not found')
        return super().translate_path(path[len(PATH) - 1:])

    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

    def log_message(self, *a):
        pass


def server(port):
    return http.server.ThreadingHTTPServer(('127.0.0.1', port), functools.partial(Handler, directory=OUT))


if __name__ == '__main__':
    build()
    if '--serve' in sys.argv[1:]:
        with server(PORT) as s:
            print(f'http://localhost:{PORT}{PATH}   (Ctrl+C stops it)', flush=True)
            try:
                s.serve_forever()
            except KeyboardInterrupt:
                pass

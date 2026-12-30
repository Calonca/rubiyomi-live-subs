#!/usr/bin/env python3
"""Serves a page on this computer that shows what the word finder finds: paste a text, press a word for its dictionary form, reading, inflection and meanings.

    python3 tool/word_page.py [PORT]      after tool/build.sh words dict

In the terminal, in a checkout of rubiyomi-core: cargo run --release -p word-parser-tools --bin words PATH/TO/target/dict/words.pack TEXT
"""
import functools
import http.server
import os
import sys

TOOL = os.path.dirname(os.path.abspath(__file__))


class Handler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path):
        return os.path.join(TOOL, 'word_page.html') if path == '/' else super().translate_path(path)

    def log_message(self, *a):
        pass


def serve(port):
    return http.server.ThreadingHTTPServer(('127.0.0.1', port), functools.partial(Handler, directory=os.path.join(os.path.dirname(TOOL), 'extension')))


if __name__ == '__main__':
    server = serve(int(sys.argv[1]) if len(sys.argv) > 1 else 8791)
    print(f'http://localhost:{server.server_address[1]}/')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass

#!/usr/bin/env python3
"""Checks in a headless Chrome of its own that the offscreen page (speech engine, dictionary) is
closed a minute after its last work, and its memory is free again. Takes about three minutes.

Checks: a model download longer than a minute is not cut off; the page is closed also while Chrome
has put the service worker to sleep; work after that opens it again. The order of Start, Stop
and closing is in tool/test_offscreen_page.mjs.

    python3 tool/test_close.py
"""
import http.server
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from headless import HeadlessChrome, load_extension  # noqa: E402
from test_menu import EXT_DIR, wait  # noqa: E402

SLOW_S = 80  # how long the model's server keeps the download waiting
asked = []
answered = []


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        asked.append(time.time())
        time.sleep(max(0, asked[0] + SLOW_S - time.time()))
        answered.append(time.time())
        self.send_error(404)


def main():
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    chrome = HeadlessChrome(extra_args=['--enable-unsafe-extension-debugging'])
    try:
        b = chrome.browser_cdp()
        ext = load_extension(b, EXT_DIR, ['http://127.0.0.1/*'])
        urls = lambda: [t['url'].split('/')[-1] for t in b.call('Target.getTargets', {'filter': [{}]})['targetInfos'] if ext in t['url']]  # noqa: E731
        is_open = lambda: 'offscreen.html' in urls()  # noqa: E731
        asleep = lambda: 'background.js' not in urls()  # noqa: E731
        wait(lambda: not asleep(), 'the service worker')

        # DevTools is never attached to the service worker: that would keep it awake.
        def tell(js):
            """Runs js in a page of the extension, which is closed again."""
            t = b.call('Target.createTarget', {'url': f'chrome-extension://{ext}/popup.html'})['targetId']
            s = b.call('Target.attachToTarget', {'targetId': t, 'flatten': True})['sessionId']
            wait(lambda: b.evaluate("document.readyState === 'complete' && !!chrome.runtime?.sendMessage", session_id=s), "the extension's page")
            r = b.evaluate(js, session_id=s)
            b.call('Target.closeTarget', {'targetId': t})
            return r

        base = f'http://127.0.0.1:{srv.server_address[1]}/models'
        tell(f"chrome.runtime.sendMessage({{ type: 'PREFETCH_MODEL', baseUrl: '{base}' }}).catch(() => {{}}); new Promise((r) => setTimeout(r, 1500, 1))")
        wait(lambda: asked, 'the download')
        while time.time() < asked[0] + SLOW_S - 1:
            assert is_open(), f'closed {time.time() - asked[0]:.0f} s into the download'
            time.sleep(1)
        print(f'ok   open for the {SLOW_S} s of a download')

        wait(lambda: answered, 'the end of the download')
        slept = False
        while is_open():
            slept = slept or asleep()
            assert time.time() < answered[-1] + 75, 'still open'
            time.sleep(0.2)
        took = time.time() - answered[-1]
        assert took > 55 and slept, (took, slept)
        print(f'ok   closed {took:.0f} s after it, the service worker was asleep')

        assert tell("chrome.runtime.sendMessage({ type: 'CLEAR_CACHE' }).then((r) => r.ok)") is True
        assert is_open()
        print('ok   opened again for new work')
    finally:
        chrome.close()


if __name__ == '__main__':
    main()

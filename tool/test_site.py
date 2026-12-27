#!/usr/bin/env python3
"""Headless check of the website (site/, tool/make_site.py) without a graphics card.

The built page is served under the folder it has on GitHub Pages. The test checks that:
  - it loads without errors, asks no other host for anything, and its policy blocks other hosts,
    for the worker with the speech engine too;
  - the example video plays, stops at a click and opens a word card;
  - a file that cannot be read, a file that is too long, a missing WebGPU, a refused microphone and
    a second try each give their message;
  - it fits on a phone.

    python3 tool/test_site.py [screenshot-dir]
Speech itself is not tested here: that needs the model and a graphics card.
"""
import base64
import json
import os
import struct
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_site  # noqa: E402
from headless import CDPClient, HeadlessChrome  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else None


def wav(path, seconds, rate=8000):
    n = int(seconds * rate)
    with open(path, 'wb') as f:
        f.write(b'RIFF' + struct.pack('<I', 36 + n) + b'WAVEfmt ' + struct.pack('<IHHIIHH', 16, 1, 1, rate, rate, 1, 8) + b'data' + struct.pack('<I', n))
        f.write(b'\x80' * n)


def main():
    make_site.build()
    srv = make_site.server(0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    home = f'http://localhost:{srv.server_address[1]}{make_site.PATH}'
    chrome = HeadlessChrome(['--window-size=1280,900', '--use-fake-device-for-media-stream'])
    try:
        page = next(t for t in chrome.list_targets() if t['type'] == 'page')
        p = CDPClient(page['webSocketDebuggerUrl'])
        for domain in ('Runtime', 'Log', 'Network', 'Page', 'DOM'):
            p.call(f'{domain}.enable')

        def until(js, what, seconds=10):
            end = time.time() + seconds
            while not p.evaluate(js):
                assert time.time() < end, f'{what}: {p.evaluate("document.getElementById(`stage`).innerText")}'
                time.sleep(0.1)
            print('ok  ', what, flush=True)

        def click(js):
            x, y = p.evaluate(f"(() => {{ const e = {js}; e.scrollIntoView({{ block: 'center', behavior: 'instant' }}); const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; }})()")
            for kind in ('mousePressed', 'mouseReleased'):
                p.call('Input.dispatchMouseEvent', {'type': kind, 'x': x, 'y': y, 'button': 'left', 'clickCount': 1})

        def give(path):
            file = p.call('Runtime.evaluate', {'expression': "document.getElementById('file')"})['result']['objectId']
            p.call('DOM.setFileInputFiles', {'files': [path], 'objectId': file})

        def picture(name, of='stage'):
            if OUT:
                p.evaluate(f"document.getElementById('{of}').scrollIntoView({{ block: 'center', behavior: 'instant' }})")
                os.makedirs(OUT, exist_ok=True)
                with open(os.path.join(OUT, name + '.png'), 'wb') as f:
                    f.write(base64.b64decode(p.call('Page.captureScreenshot')['data']))

        panel = "document.querySelector('#stage[data-state=panel] #panel')?.innerText.includes(%s)"
        p.call('Page.navigate', {'url': home})
        until("document.getElementById('lang')?.length === 15", 'the page loads, with the languages')
        assert p.evaluate("document.getElementById('lang').value") == 'auto'
        until("document.fonts.ready.then(() => ['400 17px \"Zen Kaku Gothic New\"', '900 40px \"Zen Old Mincho\"'].every((f) => document.fonts.check(f)))", 'its own fonts are there')

        p.evaluate("document.getElementById('screen').scrollIntoView({ block: 'center', behavior: 'instant' })")
        until("document.getElementById('hit').dataset.show === 'pause'", 'the example video plays by itself')
        until("document.querySelectorAll('#screen .rw-word').length > 1", 'its line has words')
        click("document.getElementById('hit')")
        until("document.getElementById('hit').dataset.show === 'play'", 'a click stops it')
        click("document.querySelector('#screen .cls-slot-bottom .rw-word')")
        until("!!document.querySelector('.cardhost')?.shadowRoot.querySelector('.meaning')", 'a word opens its card')
        assert p.evaluate("getComputedStyle(document.querySelector('.cardhost').shadowRoot.querySelector('.card')).position") == 'absolute', 'the card has no style'
        picture('card', 'screen')

        # Chrome from Flathub reads only its own profile folder.
        bad, long, good = (os.path.join(chrome.udir, n) for n in ('bad.mp3', 'long.wav', 'good.wav'))
        with open(bad, 'wb') as f:
            f.write(b'not a sound' * 100)
        wav(long, 31 * 60)
        wav(good, 2)
        give(bad)
        until(panel % "'cannot read the sound in this file'", 'a file that cannot be read')
        picture('file')
        give(long)
        until(panel % "'too long'", 'a file that is too long')
        give(good)
        until(panel % "'cannot use your graphics card'", 'no WebGPU, with a file')
        assert p.evaluate(panel % "'chrome://flags/#enable-vulkan'")
        picture('gpu')
        # The page now finds a graphics card, so Try again starts the worker, which finds none.
        p.evaluate("Object.defineProperty(navigator, 'gpu', { value: { requestAdapter: async () => { window.asked = true; return { features: new Set(), limits: {}, info: {} }; } } }); 1")
        p.evaluate("document.querySelector('#panel .on').old = true")
        click("document.querySelector('#panel .on')")
        until("window.asked && !document.querySelector('#panel .on')?.old && " + panel % "'cannot use your graphics card'", 'Try again, and the worker with the engine starts')
        p.call('Browser.setPermission', {'permission': {'name': 'microphone'}, 'setting': 'denied', 'origin': home[:home.index('/', 8)]})
        p.evaluate("document.getElementById('start').click()")
        until(panel % "'did not allow the microphone'", 'a refused microphone')
        assert p.evaluate("document.getElementById('delay').getClientRects().length") == 0, 'a delay is shown, but nothing was measured'

        p.call('Emulation.setDeviceMetricsOverride', {'width': 390, 'height': 844, 'deviceScaleFactor': 1, 'mobile': True})
        assert p.evaluate('document.documentElement.scrollWidth') <= 390, 'the page is wider than a phone'

        events, p.events = p.events, []
        asked = [e['params']['request']['url'] for e in events if e['method'] == 'Network.requestWillBeSent']
        other = [u for u in asked if not u.startswith((home, 'blob:', 'data:'))]
        assert not other, f'asked for {other}'
        wrong = [e for e in events if e['method'] == 'Runtime.exceptionThrown' or (e['method'] == 'Log.entryAdded' and e['params']['entry']['level'] == 'error')
                 or (e['method'] == 'Runtime.consoleAPICalled' and e['params']['type'] == 'error')]
        assert not wrong, json.dumps(wrong, indent=1)[:3000]
        print('ok   no errors, and nothing from other hosts')

        # The policy, for the page and for a worker made as engine.js makes it.
        ask = "fetch('https://example.com/', { mode: 'no-cors' }).then(() => 'open', () => 'blocked')"
        assert p.evaluate(ask) == 'blocked'
        worker = f"new Promise((r) => {{ new Worker(URL.createObjectURL(new Blob([{json.dumps(ask + '.then(postMessage)')}]))).onmessage = (e) => r(e.data); }})"
        assert p.evaluate(worker) == 'blocked'
        print('ok   the policy blocks other hosts, in the worker too')
    except Exception:
        print(json.dumps([e['params'] for e in p.events if e['method'] in ('Log.entryAdded', 'Runtime.exceptionThrown')], indent=1)[:3000])
        raise
    finally:
        chrome.close()
        srv.shutdown()


if __name__ == '__main__':
    main()

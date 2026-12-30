#!/usr/bin/env python3
"""Headless check of the subtitle cache (extension/subs_cache.js) on a real 60 s video.

Lines are sent as the engine worker sends them (wall-clock stamps of their audio); the test
then seeks back into the heard part, plays on past it, seeks elsewhere and changes the rate,
and reads the cache's state in the extension's own (isolated) world.

    python3 tool/test_cache.py [screenshot-dir]
Needs ffmpeg for the test video.
"""

import base64
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from headless import HeadlessChrome, load_extension  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT_DIR = os.path.join(ROOT, 'extension')
OUT = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix='rubiyomi-subs-shots-')
os.makedirs(OUT, exist_ok=True)

# 芥川龍之介「羅生門」(1915), public domain.
LINE_A = 'ある日の暮方の事である。'
LINE_B = '一人の下人が、羅生門の下で雨やみを待っていた。'

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Captions test</title>
<style>body{margin:0;background:#111}video{display:block;margin:40px auto;width:1120px;height:630px}</style>
</head><body><video id="v" muted></video><script>
fetch('/v.webm').then(r => r.blob()).then(b => { const v = document.getElementById('v'); v.src = URL.createObjectURL(b); v.play(); });
</script></body></html>"""


def make_video():
    path = os.path.join(tempfile.mkdtemp(prefix='subs-cache-test-'), 'v.webm')
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc=size=320x180:rate=15',
                    '-f', 'lavfi', '-i', 'sine=frequency=440', '-t', '60', '-c:v', 'libvpx', '-b:v', '150k',
                    '-c:a', 'libopus', path], check=True)
    with open(path, 'rb') as f:
        return f.read()


def serve(video):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            data, kind = (video, 'video/webm') if self.path == '/v.webm' else (PAGE.encode(), 'text/html; charset=utf-8')
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv.server_address[1]


def wait(fn, what, timeout=30, every=0.1):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = fn()
        if last:
            return last
        time.sleep(every)
    raise AssertionError(f'timed out waiting for {what} (last: {last!r})')


def near(a, b, tol=0.25):
    return abs(a - b) <= tol


def main():
    port = serve(make_video())
    base = f'http://127.0.0.1:{port}'
    chrome = HeadlessChrome(extra_args=['--enable-unsafe-extension-debugging', '--window-size=1280,800'])
    try:
        b = chrome.browser_cdp()
        ext_id = load_extension(b, EXT_DIR, ['http://127.0.0.1/*'])
        sw_t = wait(lambda: next((t for t in b.call('Target.getTargets')['targetInfos'] if t['type'] == 'service_worker' and ext_id in t['url']), None), 'worker')
        sw = b.call('Target.attachToTarget', {'targetId': sw_t['targetId'], 'flatten': True})['sessionId']
        ev = lambda expr: b.evaluate(expr, session_id=sw)  # noqa: E731
        # A just-started worker may not have its extension APIs yet.
        wait(lambda: b.call('Runtime.evaluate', {'expression': "typeof chrome !== 'undefined' && !!chrome.storage", 'returnByValue': True}, session_id=sw).get('result', {}).get('value'), 'the extension worker')
        ev("chrome.storage.local.set({ asrConfig: { lang: 'ja' } }).then(() => true)")

        target = b.call('Target.createTarget', {'url': base + '/'})['targetId']
        page = b.call('Target.attachToTarget', {'targetId': target, 'flatten': True})['sessionId']
        b.call('Page.enable', session_id=page)
        b.call('Emulation.setDeviceMetricsOverride', {'width': 1280, 'height': 720, 'deviceScaleFactor': 1, 'mobile': False}, session_id=page)
        pev = lambda expr: b.evaluate(expr, session_id=page)  # noqa: E731
        wait(lambda: pev("document.getElementById('v')?.currentTime > 0.2"), 'the video to play')
        tab = ev(f"chrome.tabs.query({{}}).then(ts => ts.find(t => (t.url || t.pendingUrl || '').startsWith('{base}') || t.title === 'Captions test').id)")
        ev(f"chrome.scripting.executeScript({{ target: {{ tabId: {tab} }}, files: ['japanese.js', 'words_ui.js', 'subs_cache.js', 'content.js'] }}).then(() => true)")

        # The extension's isolated world on the page.
        b.call('Runtime.enable', session_id=page)
        ctx = wait(lambda: next((e['params']['context']['id'] for e in b.events
                                 if e.get('method') == 'Runtime.executionContextCreated' and e.get('sessionId') == page
                                 and e['params']['context'].get('name') == 'Rubiyomi Live Subs'), None), 'the isolated world')

        def iev(expr):
            r = b.call('Runtime.evaluate', {'expression': expr, 'contextId': ctx, 'returnByValue': True, 'awaitPromise': True}, session_id=page)
            if 'exceptionDetails' in r:
                raise RuntimeError(r['exceptionDetails'])
            return r['result'].get('value')

        # Record what the cache asks of the engine.
        iev("""(() => { window.__ctl = []; const o = chrome.runtime.sendMessage.bind(chrome.runtime);
              chrome.runtime.sendMessage = (m, ...a) => { if (m && m.type === 'ASR_CONTROL') window.__ctl.push(m); return o(m, ...a); }; return true; })()""")
        state = lambda: iev('window.__rubiyomiSubs.state()')  # noqa: E731
        ctl = lambda: iev('window.__ctl')  # noqa: E731
        send = lambda msg: ev(f'chrome.tabs.sendMessage({tab}, {json.dumps(msg)}).then(() => true, () => true)')  # noqa: E731
        lines_js = """(() => { const r = document.getElementById('cohere-live-sub-host').shadowRoot;
            return [...r.querySelectorAll('.cls-line')].filter(l => !l.classList.contains('cls-empty')).map(l => l.textContent); })()"""

        send({'type': 'OVERLAY_SHOW', 'state': 'running'})
        st = wait(lambda: (lambda s: s if s['key'] else None)(state()), 'the video key')
        print('key:', st['key'])
        assert st['key'] == f'ja|{base}/|60', st

        # Heard so far: A at 1.0-2.5 s and B at 3.0-4.5 s of the video, then quiet.
        wait(lambda: pev("document.getElementById('v').currentTime > 5.2"), 'video time 5.2')
        wall, ct = pev("[Date.now(), document.getElementById('v').currentTime]")
        at = lambda t: wall - (ct - t) * 1000  # noqa: E731
        send({'type': 'SUBTITLE_UPDATE', 'isFinal': True, 'finalized': LINE_A, 'segments': [{'text': LINE_A, 'startWall': at(1.0), 'endWall': at(2.5)}], 'audioWall': at(2.9)})
        send({'type': 'SUBTITLE_UPDATE', 'isFinal': True, 'finalized': LINE_B, 'segments': [{'text': LINE_B, 'startWall': at(3.0), 'endWall': at(4.5)}], 'audioWall': at(4.9)})
        send({'type': 'SUBTITLE_UPDATE', 'isFinal': False, 'committed': '', 'partial': '', 'isSpeech': False, 'audioWall': wall})
        st = state()
        print('lines:', [(round(l['s'], 2), round(l['e'], 2), l['t']) for l in st['lines']], 'run:', st['run'])
        assert len(st['lines']) == 2 and near(st['lines'][0]['s'], 1.0) and near(st['lines'][0]['e'], 2.5) and near(st['lines'][1]['s'], 3.0), st
        assert near(st['run']['e'], ct), st

        # The player corrects the length of the video in the middle of a sentence: same video. Nothing is reset, the
        # lines stay, and the sentence is stored whole. (The length is replaced in the extension's own world.)
        n = len(ctl())
        length = lambda x: iev(f"Object.defineProperty(document.getElementById('v'), 'duration', {{ configurable: true, get: () => {x} }}); true")  # noqa: E731
        t0 = pev("document.getElementById('v').currentTime")
        for x, key in ((61.4, f'ja|{base}/|61'), ('NaN', f'ja|{base}/|61'), (75, f'ja|{base}/|75')):
            length(x)
            time.sleep(0.4)
            st = state()
            assert st['key'] == key and len(st['lines']) == 2 and st['run'], (x, st)
        wall, ct = pev("[Date.now(), document.getElementById('v').currentTime]")
        send({'type': 'SUBTITLE_UPDATE', 'isFinal': True, 'finalized': 'whole', 'segments': [{'text': 'whole', 'startWall': at(t0 - 0.3), 'endWall': wall - 100}], 'audioWall': wall})
        st = state()
        assert ctl()[n:] == [] and len(st['lines']) == 3 and near(st['lines'][2]['s'], t0 - 0.3) and near(st['lines'][2]['e'], ct - 0.1), (ctl()[n:], st)
        iev("delete document.getElementById('v').duration; true")
        wait(lambda: state()['key'] == f'ja|{base}/|60', 'the old length')
        wait(lambda: pev("document.getElementById('v').currentTime > " + str(ct + 0.3)), 'a little more')
        wall, ct = pev("[Date.now(), document.getElementById('v').currentTime]")
        send({'type': 'SUBTITLE_UPDATE', 'isFinal': False, 'committed': '', 'partial': '', 'isSpeech': False, 'audioWall': wall})
        print('length changed three times: nothing reset, lines', len(state()['lines']))

        # Seek back into the middle of A: cached lines, recognition held, A on screen.
        pev("document.getElementById('v').currentTime = 1.6")
        st = wait(lambda: (lambda s: s if s['mode'] == 'replay' else None)(state()), 'replay mode')
        print('after seek to 1.6:', st['mode'], 'covered', [[round(x, 2) for x in c] for c in st['covered']], 'control', ctl()[-1])
        assert ctl()[-1] == {'type': 'ASR_CONTROL', 'hold': True, 'reset': True}, ctl()
        assert near(st['covered'][0][1], ct), st
        shown = wait(lambda: (lambda ls: ls if ls and ls[-1] == LINE_A else None)(pev(lines_js)), 'line A from the cache')
        print('on screen:', shown, '|', pev("document.getElementById('cohere-live-sub-host').shadowRoot.querySelector('.cls-status-text')?.title"))
        # The engine's lines are not shown while the cache plays.
        send({'type': 'SUBTITLE_UPDATE', 'isFinal': True, 'finalized': 'NOT SHOWN', 'audioWall': wall})
        time.sleep(0.3)
        assert 'NOT SHOWN' not in pev(lines_js), pev(lines_js)

        # Plays on into B: B replaces A (cached lines play as one synced line).
        shown = wait(lambda: (lambda ls: ls if ls and ls[-1] == LINE_B else None)(pev(lines_js)), 'line B from the cache')
        print('at', round(pev("document.getElementById('v').currentTime"), 2), 'on screen:', shown)
        assert shown == [LINE_B], shown  # one synced line at a time
        data = b.call('Page.captureScreenshot', {'format': 'png'}, session_id=page)['data']
        with open(os.path.join(OUT, 'cache-replay.png'), 'wb') as f:
            f.write(base64.b64decode(data))

        # Past the heard part: recognition resumes. The line is over, but stays while the pointer is on it.
        wait(lambda: pev(lines_js) == ['whole'], 'the last line heard')
        x, y = pev("(() => { const r = document.getElementById('cohere-live-sub-host').shadowRoot.querySelector('.cls-slot-bottom .cls-line').getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()")
        b.call('Input.dispatchMouseEvent', {'type': 'mouseMoved', 'x': x, 'y': y}, session_id=page)
        st = wait(lambda: (lambda s: s if s['mode'] == 'live' else None)(state()), 'live again', timeout=10)
        time.sleep(3)  # without the pointer it goes after 2.5 s at most
        assert pev(lines_js) == ['whole'], pev(lines_js)
        b.call('Input.dispatchMouseEvent', {'type': 'mouseMoved', 'x': 5, 'y': 5}, session_id=page)
        wait(lambda: pev(lines_js) == [], 'the line to go after the pointer', timeout=4)
        print('resumed at', round(pev("document.getElementById('v').currentTime"), 2), 'control', ctl()[-1])
        assert ctl()[-1] == {'type': 'ASR_CONTROL', 'hold': False, 'reset': True}, ctl()

        # Seek to an unheard part: stays live, the engine drops its line in progress.
        n = len(ctl())
        pev("document.getElementById('v').currentTime = 30")
        wait(lambda: len(ctl()) > n, 'a reset')
        assert state()['mode'] == 'live' and ctl()[-1] == {'type': 'ASR_CONTROL', 'reset': True}, (state(), ctl())

        # Twice the speed: wall time maps to video time at the rate.
        pev("document.getElementById('v').playbackRate = 2")
        time.sleep(1.5)
        wall, ct = pev("[Date.now(), document.getElementById('v').currentTime]")
        send({'type': 'SUBTITLE_UPDATE', 'isFinal': True, 'finalized': 'rate two', 'segments': [{'text': 'rate two', 'startWall': wall - 1000, 'endWall': wall - 400}], 'audioWall': wall})
        line = next(l for l in state()['lines'] if l['t'] == 'rate two')
        print('at 2x:', round(line['s'], 2), round(line['e'], 2), 'expected', round(ct - 2.0, 2), round(ct - 0.8, 2))
        assert near(line['s'], ct - 2.0, 0.3) and near(line['e'], ct - 0.8, 0.3), line

        # A line whose audio spans a seek has no place in the video and is not stored.
        before = len(state()['lines'])
        w0 = pev('Date.now()')
        pev("document.getElementById('v').currentTime = 45")
        time.sleep(0.4)
        send({'type': 'SUBTITLE_UPDATE', 'isFinal': True, 'finalized': 'across a seek', 'segments': [{'text': 'across a seek', 'startWall': w0 - 500, 'endWall': w0 + 300}], 'audioWall': w0 + 300})
        assert len(state()['lines']) == before, state()['lines']

        # Look-ahead: a source hands in lines and the stretch it heard past currentTime.
        status_js = "document.getElementById('cohere-live-sub-host').shadowRoot.querySelector('.cls-status-text')?.title"
        pev("document.getElementById('v').playbackRate = 1")
        ct = pev("document.getElementById('v').currentTime")
        iev(f"window.__rubiyomiSubs.aheadStart('test'); window.__rubiyomiSubs.aheadCovered({ct + 0.6}, {ct + 20}); window.__rubiyomiSubs.aheadLine('先の行', {ct + 0.8}, {ct + 2.5}); true")
        st = wait(lambda: (lambda t: t if t and t.endswith(' s ready ahead') else None)(pev(status_js)), 'the Ahead status')
        print('look-ahead status:', st, '| on screen:', wait(lambda: (lambda ls: ls if ls and ls[-1] == '先の行' else None)(pev(lines_js)), 'the line from ahead'))
        assert 17 <= int(st.split()[0]) <= 20, st
        label = lambda: pev("(() => { const r = document.getElementById('cohere-live-sub-host').shadowRoot; return [r.querySelector('.cls-status-text').textContent, r.querySelector('.cls-root').dataset.source]; })()")  # noqa: E731
        assert label() == ['Look-ahead', 'ahead'], label()
        # A source that comes and goes within a second does not change the word.
        pev("""(() => { const e = document.getElementById('cohere-live-sub-host').shadowRoot.querySelector('.cls-status-text');
            window.said = []; new MutationObserver(() => window.said.push(e.textContent)).observe(e, { childList: true, characterData: true, subtree: true }); return true; })()""")
        for _ in range(4):
            iev('window.__rubiyomiSubs.aheadStop(); true')
            time.sleep(0.5)
            iev("window.__rubiyomiSubs.aheadStart('test'); true")
            time.sleep(0.3)
        assert pev('window.said') == [] and label()[0] == 'Look-ahead', pev('window.said')
        iev('window.__rubiyomiSubs.aheadStop(); true')
        st = wait(lambda: (lambda t: t if t == 'Ready' else None)(pev(status_js)), 'Ready')
        print('without look-ahead:', st)
        assert label() == ['Cached', 'cache'], label()
        pev("document.getElementById('v').currentTime = 10")
        st = wait(lambda: 'live' if pev(status_js) == '' or pev(status_js).endswith('behind the sound') else None, 'live')
        print('unheard part:', st)
        assert label() == ['Live', 'live'] and pev('window.said') == ['Cached', 'Live'], (label(), pev('window.said'))

        # Another video in the same player, on the same page: a new store and a reset.
        n = len(ctl())
        length('NaN')  # as in a real player: no length until the new video has loaded
        pev("fetch('/v.webm').then(r => r.blob()).then(b => { const v = document.getElementById('v'); v.src = URL.createObjectURL(b); return v.play(); }).then(() => true)")
        length(90)
        st = wait(lambda: (lambda s: s if s['key'] == f'ja|{base}/|90' else None)(state()), 'the other video')
        wait(lambda: {'type': 'ASR_CONTROL', 'reset': True} in ctl()[n:], 'its reset')
        assert not st['lines'], st

        print('ALL CACHE CHECKS PASSED')
    finally:
        chrome.close()


if __name__ == '__main__':
    main()

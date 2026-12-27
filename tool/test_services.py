#!/usr/bin/env python3
"""Checks jpdb.io, jiten.moe and WaniKani in a headless Chrome of its own, against stand-ins of
the services with made-up cards. Every other address is blocked, so nothing real is asked.

Checks: what their answers are read as; words coloured by card or stage, and coloured again
when a state changes; the word card's link, buttons and reasons; what a grade, an added card
and a review send; captions split by jiten.moe; the key goes to its own service only; no line and no word leaves before
the user agrees in the popup, and none after changing back; on a page with copy protection
(Chrome's own Clear Key) only what the user clicks is sent.

    python3 tool/test_services.py [screenshot-dir]
Needs openssl for the stand-ins' certificate and ffmpeg for the test video.
"""
import base64
import datetime
import http.server
import json
import os
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from headless import HeadlessChrome  # noqa: E402
from test_ahead import make_media, open_page, serve  # noqa: E402
from test_menu import EXT_DIR, OUT, PAGE, wait  # noqa: E402

LINE = '下人は雨やみを待っていた。'  # 芥川龍之介「羅生門」(1915), public domain
IDS = {}  # spelling -> JMdict id, filled from the bundled dictionary
calls = {'jiten': [], 'wanikani': [], 'jpdb': []}
reviewed = {}


def day(offset):
    return (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=offset)).strftime('%Y-%m-%dT%H:%M:%S.000000Z')


def jiten(path, body):
    if path == 'reader/ping':
        return None
    if path == 'user/vocabulary/cards':
        return [{'wordId': IDS['下人'], 'readingIndex': 0, 'wordText': '下人', 'state': 1, 'due': '2999-01-01T00:00:00'}]
    if path == 'reader/lookup-vocabulary':
        known = {IDS['下人']: [1], IDS['待つ']: [4, 2]}
        return {'result': [known.get(w, [0]) for w, _ in body['words']]}
    if path in ('srs/review', 'srs/set-vocabulary-state') or path.startswith('user/vocabulary/add/'):
        reviewed['jiten'] = True
        return None
    if path.endswith('/known-state'):
        return [2 if reviewed.get('jiten') else 4]
    if path == 'reader/parse':
        def word(id, start, length):
            return {'wordId': id, 'readingIndex': 0, 'start': start, 'end': start + length, 'length': length}
        return {'tokens': [[word(IDS['下人'], 0, 2), word(0, 2, 1), word(1171900, 3, 1), word(IDS['待つ'], 7, 5)] for _ in body['text']],
                'vocabulary': [
                    {'wordId': IDS['下人'], 'readingIndex': 0, 'spelling': '下人', 'reading': '下人[げにん]', 'partsOfSpeech': ['n'], 'meaningsChunks': [['menial', 'servant']]},
                    {'wordId': 1171900, 'readingIndex': 0, 'spelling': '雨', 'reading': '雨[あめ]', 'partsOfSpeech': ['n'], 'meaningsChunks': [['rain']]},
                    {'wordId': IDS['待つ'], 'readingIndex': 0, 'spelling': '待つ', 'reading': '待[ま]つ', 'partsOfSpeech': ['v5t'], 'meaningsChunks': [['to wait']]}]}
    raise KeyError(path)


def wanikani(path, body):
    def vocab(id, characters, reading):
        return {'id': id, 'object': 'vocabulary', 'data': {'characters': characters, 'hidden_at': None, 'document_url': f'https://www.wanikani.com/vocabulary/{characters}',
                                                           'readings': [{'reading': reading, 'primary': True, 'accepted_answer': True}]}}

    def assigned(id, subject, stage, started, available):
        return {'id': id, 'object': 'assignment', 'data': {'subject_id': subject, 'srs_stage': stage, 'unlocked_at': day(-9), 'started_at': day(-8) if started else None,
                                                           'available_at': None if available is None else day(available), 'hidden': False}}

    def page(data, after=None):
        return {'object': 'collection', 'total_count': 2, 'data_updated_at': day(0), 'data': data,
                'pages': {'per_page': 1, 'next_url': after and f'https://api.wanikani.com/v2/subjects?page_after_id={after}'}}
    if path == 'user':
        return {'data': {'username': 'reader', 'level': 5, 'subscription': {'max_level_granted': 3}}}
    if path.startswith('subjects'):
        return page([vocab(2, '下人', 'げにん')]) if 'page_after_id' in path else page([vocab(1, '待つ', 'まつ')], 1)
    if path.startswith('assignments'):
        return page([assigned(11, 1, 4, True, -1), assigned(12, 2, 0, False, None)])
    if path == 'reviews':
        return {'resources_updated': {'assignment': assigned(11, 1, 5, True, 1)}}
    raise KeyError(path)


def jpdb(path, body):
    if path == 'parse':
        return {'tokens': [[] for _ in body['text']] if isinstance(body['text'], list) else [], 'vocabulary': []}
    if path == 'deck/list-vocabulary':
        return {'vocabulary': [[IDS['下人'], 1]]}
    if path == 'lookup-vocabulary':
        return {'vocabulary_info': [['下人', 'げにん', ['learning']] for _ in body['list']]}
    return {'decks': [[1, 'Deck']]} if path == 'list-user-decks' else {'vocabulary': []}


def stand_in(name, prefix, answer, cert):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, status, data=b''):
            self.send_response(status)
            for k, v in (('Content-Length', str(len(data))), ('Access-Control-Allow-Origin', '*'), ('Access-Control-Allow-Headers', 'authorization, content-type, wanikani-revision')):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self):
            self.reply(200)

        def do_GET(self):
            n = int(self.headers.get('Content-Length') or 0)
            body = json.loads(self.rfile.read(n)) if n else None
            path = self.path.removeprefix(prefix)
            calls[name].append((self.command, urllib.parse.unquote(path), body, self.headers.get('Authorization')))
            try:
                got = answer(path, body)
            except KeyError:
                return self.reply(404, b'{}')
            self.reply(200, b'' if got is None else json.dumps(got).encode())

        do_POST = do_GET

    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert)
    srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv.server_address[1]


def page_server():
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(PAGE.encode())

    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f'http://127.0.0.1:{srv.server_address[1]}/'


# What the subtitles send by themselves: lines, and the words in them.
BY_ITSELF = ('parse', 'reader/parse', 'reader/lookup-vocabulary')


def protected_pages(b, ext, ev, store, holding, words):
    media = make_media()
    base, elsewhere = (f'http://127.0.0.1:{serve(media)}' for _ in range(2))  # two origins
    by_itself = lambda name: [c for c in calls[name] if c[1] in BY_ITSELF]  # noqa: E731

    def open_tab(query):
        p = open_page(b, ext, f'{base}/?{query}', hook_first=False)
        wait(lambda: p.pev('window.fed === true'), 'the video')
        return p

    def start(p):
        p.inject(hook=True)
        p.send({'type': 'OVERLAY_SHOW', 'state': 'running'})

    def say(p, text, w=words):
        found = {text: w}
        for m in ({'type': 'SUBTITLE_UPDATE', 'isFinal': False, 'committed': text[:-1], 'partial': text[-1:]},
                  {'type': 'SUBTITLE_UPDATE', 'isFinal': True, 'finalized': text},
                  {'type': 'AHEAD_UPDATE', 'piece': 1, 'lines': [{'text': text, 's': 1, 'e': 2}]}):
            ev(f"chrome.runtime.sendMessage({json.dumps({**m, 'tabId': p.tab, 'words': found})}).then(() => 1, () => 1)")

    def ask(p, text):
        # As words_ui.js does for a line that came without its words.
        r = p.iev(f"chrome.runtime.sendMessage({{ type: 'words-parse', texts: [{json.dumps(text)}] }})")
        assert r['ok'], r
        return {w['spelling'] for w in r['results'][0]}

    def note(p):
        # The popup's words screen while the captions run in this tab.
        state = {'state': 'running', 'activeTabId': p.tab} if p else {'state': 'idle', 'activeTabId': None}
        ev(f"chrome.storage.session.set({{ asrLiveSession: {json.dumps(state)} }}).then(() => chrome.runtime.sendMessage({{ type: 'GET_STATE' }})).then(() => 1)")
        time.sleep(2)
        return ev("(() => { const e = document.getElementById('protectedNote'); return e.checkVisibility() ? e.textContent : null; })()")

    def embed(p, allow, w, h, path='/?fmt=file', origin=elsewhere):
        # In place of the frame before.
        p.pev(f"""new Promise((done) => {{ document.querySelector('iframe')?.remove(); const f = document.createElement('iframe');
            f.allow = {json.dumps(allow)}; f.src = {json.dumps(origin + path)}; f.style.cssText = 'border:0;width:{w}px;height:{h}px'; f.onload = () => done(true); document.body.prepend(f); }})""")

    def own_video(p, playing):
        p.pev(f"(async () => {{ const v = document.getElementById('v'); v.loop = true; v.muted = false; {'await v.play()' if playing else 'v.pause()'}; return true; }})()")

    def answer_of(p):
        return ev(f"chrome.tabs.sendMessage({p.tab}, {{ type: 'COPY_PROTECTION' }}).then(r => r.isProtected)")

    # Which frames count. Chrome lets another origin use copy protection only with the permission.
    p = open_page(b, ext, f'{base}/?fmt=file', hook_first=False)
    wait(lambda: p.pev('window.fed === true'), 'the video')
    p.inject(hook=True)
    p.send({'type': 'OVERLAY_SHOW', 'state': 'running'})
    wait(lambda: answer_of(p) is False, 'the page to answer')
    named = f'autoplay; encrypted-media {elsewhere}'
    for playing, allow, w, h, want in ((False, 'encrypted-media', 640, 360, 'maybe'), (False, 'autoplay; fullscreen', 640, 360, False),
                                       (False, "encrypted-media 'none'", 640, 360, False), (False, named, 640, 360, 'maybe'),
                                       (False, 'encrypted-media', 640, 80, 'maybe'), (False, 'encrypted-media', 1, 1, False),
                                       (True, 'encrypted-media', 728, 90, False), (True, 'encrypted-media', 1200, 700, 'maybe')):
        own_video(p, playing)
        embed(p, allow, w, h)
        assert answer_of(p) == want, (playing, allow, w, h, want, answer_of(p))
    own_video(p, True)
    p.pev("document.getElementById('v').muted = true")
    embed(p, 'encrypted-media', 640, 360)
    assert answer_of(p) == 'maybe', 'a silent video of the page does not count'
    # Of the same origin: looked into.
    own_video(p, False)
    embed(p, '', 640, 360, origin=base)
    assert answer_of(p) is False
    embed(p, '', 640, 360, '/?fmt=file&eme=first', origin=base)
    wait(lambda: answer_of(p) is True, 'the keys in a frame of the same origin')
    b.call('Target.closeTarget', {'targetId': p.target})
    print('frames: those that may hold a protected player are told from the others')

    WORDS = "[...document.getElementById('cohere-live-sub-host').shadowRoot.querySelectorAll('.rw-word')]"
    CARD = "document.querySelector('.rubiyomi-word-card')?.shadowRoot.querySelector('.card')"
    for name in ('jpdb', 'jiten'):
        settings = {'parse': name, 'cards': name, 'agreed': {'parse': name, 'cards': name}, f'{name}Key': f'made-up-{name}', 'jpdbDeck': {'id': '1', 'name': 'Deck'}}
        store(**settings)
        assert ev("chrome.runtime.sendMessage({ type: 'words-sync' })")['ok']

        # The video holds its keys before Start. Before the page has said anything, nothing is sent either.
        p = open_tab('fmt=file&eme=first')
        p.tab = ev(f"chrome.tabs.query({{}}).then(ts => ts.filter(t => t.url === {json.dumps(p.url)}).pop().id)")
        say(p, LINE)
        start(p)
        say(p, LINE)
        assert '待つ' in ask(p, LINE), 'the built-in words'
        colours = wait(lambda: p.pev(f'Object.fromEntries({WORDS}.map(s => [s.textContent, s.dataset.state || null]))'), 'the words')
        time.sleep(6)  # longer than the pauses between two calls
        assert not by_itself(name) and not holding(name, LINE), calls[name]
        # The saved card, and a word without one: jiten.moe was not asked for its state.
        assert colours['下人'] == 'learning' and colours['待っていた'] == 'not-in-deck', colours
        assert note(p) == 'This video is copy-protected, so its subtitles are looked up on this computer.'
        with open(os.path.join(OUT, f'popup-protected-{name}.png'), 'wb') as f:
            f.write(base64.b64decode(b.call('Page.captureScreenshot', {'format': 'png'}, session_id=ev.session)['data']))

        # Add on the word card sends the word, and its line where the service needs it.
        shown = '下人' if name == 'jpdb' else '待っていた'
        p.pev(f'{WORDS}.find(s => s.textContent === {json.dumps(shown)}).click()')
        wait(lambda: p.pev(f"!!{CARD}?.querySelector('.flip')"), 'the card')
        p.pev(f"{CARD}.querySelector('.flip').click()")
        for label, answer, sent in (('Add to Deck' if name == 'jpdb' else 'Add as a card', 'Added.', 'add'),
                                    ('Easy', 'Graded Easy.', 'review'),
                                    ('Never forget', 'Never forget: done.', 'never-forget' if name == 'jpdb' else 'neverForget-add')):
            button = f"[...{CARD}.querySelectorAll('.grade, .tile')].find(e => e.textContent === {json.dumps(label)} && !e.disabled)"
            wait(lambda: p.pev(f'!!{button}'), label)
            before = len(calls[name])
            p.pev(f'{button}.click()')
            wait(lambda: answer in p.pev(f'{CARD}.innerText'), answer, timeout=10)
            assert any(sent in json.dumps(c) for c in calls[name][before:]), calls[name][before:]
        assert holding(name, LINE), calls[name]

        # Another tab, not protected: sent as before.
        q = open_tab('fmt=file')
        start(q)
        assert note(q) is None
        note(None)
        store(**settings)
        say(q, '雨が止む。')
        wait(lambda: holding(name, '雨が止む'), 'the line of the other tab', timeout=8)
        if name == 'jpdb':
            ask(q, '雨が降る')
            assert holding(name, '雨が降る'), calls[name]
        else:
            wait(lambda: [c for c in calls[name] if c[1] == 'reader/lookup-vocabulary'], 'the colours of the other tab', timeout=12)
        # The next line waits a second. The protection shows meanwhile: it must not go.
        store(**settings)
        say(q, '門が開く。')
        wait(lambda: holding(name, '門が開く'), 'the first line', timeout=8)
        say(q, '門が閉まる。')
        q.pev("void useKeys(document.getElementById('v'))")
        wait(lambda: q.iev('window.__rubiyomiAheadTap.isProtected()'), 'the protection')
        n = len(by_itself(name))
        ask(q, '門の前')
        say(q, '門の外。')
        time.sleep(7)
        assert len(by_itself(name)) == n and not holding(name, '門が閉まる', '門の外', '門の前'), calls[name]

        # Loaded again without keys: the user's choice counts again.
        b.call('Page.reload', session_id=q.page)
        time.sleep(1)
        wait(lambda: q.pev('window.fed === true'), 'the video')
        say(q, '門の中。')
        time.sleep(2)
        assert not holding(name, '門の中'), calls[name]
        start(q)
        say(q, '門の上。')
        wait(lambda: holding(name, '門の上'), 'a line after loading again', timeout=8)

        # A player of another origin in the page. A small one does not count while the page's own video plays.
        embed(q, 'encrypted-media', 300, 250)
        own_video(q, True)
        assert answer_of(q) is False
        say(q, '下の門。')
        wait(lambda: holding(name, '下の門'), 'a line beside a small frame', timeout=8)
        embed(q, 'encrypted-media', 640, 360, '/?fmt=file&eme=first')
        own_video(q, False)
        assert answer_of(q) == 'maybe'
        time.sleep(6)  # what was allowed until now has gone
        n = len(by_itself(name))
        say(q, '上の門。')
        ask(q, '外の門')
        assert note(q) == 'This page embeds a player that may be copy-protected, so its subtitles are looked up on this computer.'
        note(None)
        time.sleep(5)
        assert len(by_itself(name)) == n and not holding(name, '上の門', '外の門'), calls[name]
        for t in (p, q):
            b.call('Target.closeTarget', {'targetId': t.target})
        print(f'{name}: with copy protection only the click was sent; other tabs as before')


def main():
    tmp = tempfile.TemporaryDirectory()
    cert = os.path.join(tmp.name, 'cert.pem')
    subprocess.run(['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '2', '-subj', '/CN=stand-in', '-keyout', cert + '.key', '-out', cert], check=True, stderr=subprocess.DEVNULL)
    with open(cert, 'a') as f, open(cert + '.key') as k:
        f.write(k.read())
    ports = stand_in('jiten', '/api/', jiten, cert), stand_in('wanikani', '/v2/', wanikani, cert), stand_in('jpdb', '/api/v1/', jpdb, cert)
    rules = f'MAP api.jiten.moe:443 127.0.0.1:{ports[0]}, MAP api.wanikani.com:443 127.0.0.1:{ports[1]}, MAP jpdb.io:443 127.0.0.1:{ports[2]}, MAP * ~NOTFOUND, EXCLUDE 127.0.0.1'
    chrome = HeadlessChrome(extra_args=['--enable-unsafe-extension-debugging', '--window-size=1280,800', '--ignore-certificate-errors', f'--host-resolver-rules={rules}'])
    try:
        b = chrome.browser_cdp()
        ext = b.call('Extensions.loadUnpacked', {'path': EXT_DIR})['id']

        def open_tab(url, w, h):
            t = b.call('Target.createTarget', {'url': url})['targetId']
            s = b.call('Target.attachToTarget', {'targetId': t, 'flatten': True})['sessionId']
            b.call('Emulation.setDeviceMetricsOverride', {'width': w, 'height': h, 'deviceScaleFactor': 1, 'mobile': False}, session_id=s)
            return s
        popup = open_tab(f'chrome-extension://{ext}/popup.html', 340, 600)
        page = open_tab(page_server(), 1280, 720)
        time.sleep(1)
        ev = lambda e: b.evaluate(e, session_id=popup)  # noqa: E731
        ev.session = popup
        pev = lambda e: b.evaluate(e, session_id=page)  # noqa: E731

        # What the answers are read as.
        got = ev("""(async () => { const j = await import('./words/jiten.js'), w = await import('./words/wanikani.js');
            const t = '𠮟る猫。'; // the first character takes two UTF-16 units
            const parsed = j.parseAnswer([t, 'あ'], { tokens: [[{ wordId: 7, readingIndex: 1, start: 0, length: 2 }, { wordId: 9, readingIndex: 0, start: 2, length: 1 }, { wordId: 0, readingIndex: 0, start: 3, length: 1 }], []],
              vocabulary: [{ wordId: 7, readingIndex: 1, reading: '𠮟[しか]る', partsOfSpeech: ['v5r'], meaningsChunks: [['to scold', 'to chide'], ['x']] }] });
            const a = (o) => w.stateOf({ unlocked: 1, started: 1, available: 9e15, stage: 2, hidden: false, ...o }, 1e12);
            return { parsed, lists: [[1], [4, 2], [0], [1, 7], [], [99]].map(j.stateOfList), cards: [[0, false], [2, false], [2, true], [3, false], [5, true], [6, true]].map((x) => j.cardState(...x)),
              stages: [undefined, { unlocked: null }, { started: null }, { available: 5 }, {}, { stage: 6 }, { stage: 9, available: null }, { hidden: true }].map((o) => (o ? a(o) : w.stateOf(o, 0))),
              kana: w.subject({ id: 3, object: 'kana_vocabulary', data: { characters: 'ありがとう', document_url: '', hidden_at: null } }),
              accepted: w.subject({ id: 4, object: 'vocabulary', data: { characters: '一', readings: [{ reading: 'いち', accepted_answer: true }, { reading: 'ひと', accepted_answer: false }] } }).readings,
              kanji: w.subject({ id: 5, object: 'kanji', data: { characters: '門' } }) }; })()""")
        first, second = got['parsed'][0]
        assert (first['start'], first['len'], first['spelling'], first['reading'], first['meanings'], first['reading_index']) == (0, 3, '𠮟る', 'しかる', ['to scold; to chide', 'x'], 1), first
        assert (second['start'], second['len'], second['spelling'], second['jmdict_id']) == (3, 1, '猫', 9) and got['parsed'][1] == [], got['parsed']
        assert got['lists'] == ['learning', 'due', 'not-in-deck', 'suspended', None, 'unknown'], got['lists']
        assert got['cards'] == ['due', 'known', 'due', 'learning', 'never-forget', 'suspended'], got['cards']
        assert got['stages'] == ['locked', 'locked', 'new', 'due', 'learning', 'known', 'known', None], got['stages']
        assert got['kana']['kana'] and got['kana']['readings'] == [] and got['accepted'] == ['いち'] and got['kanji'] is None, got
        print('answers are read right')

        tab = ev("chrome.tabs.query({}).then(ts => ts.find(t => t.title === 'Captions test').id)")
        ev(f"chrome.scripting.executeScript({{ target: {{ tabId: {tab} }}, files: ['japanese.js', 'words_ui.js', 'subs_cache.js', 'ahead_tap.js', 'ahead_file.js', 'content.js'] }}).then(() => true)")
        ev(f"chrome.scripting.executeScript({{ target: {{ tabId: {tab} }}, files: ['ahead_hook.js'], world: 'MAIN' }}).then(() => true)")
        ev("chrome.offscreen.createDocument({ url: 'offscreen.html', reasons: ['AUDIO_PLAYBACK'], justification: 'test' }).then(() => true)")
        words = ev(f"chrome.runtime.sendMessage({{ type: 'OFFSCREEN_WORDS_PARSE', texts: [{json.dumps(LINE)}], mode: 'offline' }}).then(r => r.results[0])")
        IDS.update({w['spelling']: w['jmdict_id'] for w in words if w['jmdict_id']})
        print('offline words:', ' '.join(f"{w['spelling']}[{w['reading']}]" for w in words))
        assert '下人' in IDS and '待つ' in IDS, IDS

        def use(**settings):
            settings['agreed'] = {k: settings.get(k) for k in ('parse', 'cards')}
            ev(f"chrome.storage.local.set({{ asrConfig: {{ lang: 'ja' }}, wordsSettings: {json.dumps(settings)} }}).then(() => true)")
            time.sleep(0.5)
            r = ev("chrome.runtime.sendMessage({ type: 'words-sync' })")
            assert r['ok'], r
            ev(f"chrome.tabs.sendMessage({tab}, {{ type: 'OVERLAY_SHOW', state: 'running' }}).then(() => true, () => true)")
            # As offscreen.js sends a finished line, with its offline words.
            ev(f"chrome.runtime.sendMessage({{ type: 'SUBTITLE_UPDATE', tabId: {tab}, isFinal: true, finalized: {json.dumps(LINE)}, isSpeech: false, words: {{ [{json.dumps(LINE)}]: {json.dumps(words)} }} }}).then(() => true, () => true)")
            return r

        def colours():
            return dict(pev("""[...document.getElementById('cohere-live-sub-host').shadowRoot.querySelectorAll('.rw-word')].map(s => [s.textContent, s.dataset.state || null])"""))

        def coloured(want):
            return wait(lambda: (lambda c: c if all(c.get(k) == v for k, v in want.items()) else None)(colours()), f'the colours {want}', timeout=15)

        def click(expr):
            x, y = wait(lambda: pev(f"(() => {{ const e = {expr}; if (!e) return null; const r = e.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; }})()"), expr, timeout=10)
            for kind in ('mouseMoved', 'mousePressed', 'mouseReleased'):
                b.call('Input.dispatchMouseEvent', {'type': kind, 'x': x, 'y': y, 'button': 'left', 'clickCount': 1}, session_id=page)

        CARD = "document.querySelector('.rubiyomi-word-card')?.shadowRoot.querySelector('.card')"

        def card(part):
            return wait(lambda: (lambda t: t if t and part in t else None)(pev(f'{CARD}?.innerText')), f'"{part}" on the card', timeout=10)

        def open_options(word):
            click(f"[...document.getElementById('cohere-live-sub-host').shadowRoot.querySelectorAll('.rw-word')].find(s => s.textContent === {json.dumps(word)})")
            wait(lambda: pev(f"!!{CARD}?.querySelector('.flip')"), 'the card')
            pev(f"{CARD}.querySelector('.flip').click()")

        def button(label):
            return f"[...{CARD}.querySelectorAll('.grade, .tile')].find(e => e.textContent === {json.dumps(label)})"

        def disabled():
            return pev(f"[...{CARD}.querySelectorAll('.grade')].map(e => e.disabled)")

        def shot(name, session=page):
            with open(os.path.join(OUT, name), 'wb') as f:
                f.write(base64.b64decode(b.call('Page.captureScreenshot', {'format': 'png'}, session_id=session)['data']))

        # jiten.moe: 下人 is a synced card; 待つ is not, and its state comes with the caption.
        use(parse='offline', cards='jiten', jitenKey='made-up-jiten')
        print('jiten.moe:', coloured({'下人': 'learning', '待っていた': 'due'}))
        open_options('待っていた')
        text = card('Open on jiten.moe')
        print('card:', text.replace('\n', ' | '))
        assert all(x in text for x in ('Add as a card', 'Never forget', 'Blacklist', 'Again', 'Easy')), text
        assert pev(f"{CARD}.querySelector('a').href") == f"https://jiten.moe/vocabulary/{IDS['待つ']}/0"
        shot('jiten-card.png')
        click(button('Good'))
        card('Graded Good')
        coloured({'待っていた': 'known'})
        click(button('Add as a card'))
        card('Added.')
        sent = [(m, p, body) for m, p, body, _ in calls['jiten']]
        assert ('POST', 'srs/review', {'wordId': IDS['待つ'], 'readingIndex': 0, 'rating': 3}) in sent, sent
        assert ('POST', f"user/vocabulary/add/{IDS['待つ']}/0", {}) in sent, sent
        n = len(sent)
        # Split by jiten.moe, whose answer leaves やみ out.
        use(parse='jiten', cards='jiten', jitenKey='made-up-jiten')
        print('split by jiten.moe:', coloured({'下人': 'learning', '雨': 'not-in-deck', '待っていた': 'due'}))
        parses = [body for _, p, body, _ in calls['jiten'] if p == 'reader/parse']
        assert parses == [{'text': [LINE]}], parses
        print('jiten.moe was asked', n, 'times, then', len(calls['jiten']) - n, 'more to split:', [p for _, p, _, _ in calls['jiten']])

        # Automatic: only lines that are Japanese for certain are sent there; 学校 could be Chinese.
        ev("chrome.storage.local.set({ asrConfig: { lang: 'auto' } }).then(() => true)")
        SURE, UNSURE = '下人は雨やみを', '学校'
        lines = [{'s': i, 'e': i + 1, 'text': t} for i, t in enumerate((UNSURE, SURE, 'Hello there.'))]
        ev(f"chrome.runtime.sendMessage({{ type: 'AHEAD_UPDATE', tabId: {tab}, lines: {json.dumps(lines)}, words: {{ {json.dumps(UNSURE)}: {json.dumps(words[:1])}, {json.dumps(SURE)}: {json.dumps(words[:1])} }} }}).then(() => true, () => true)")
        parses = lambda: [body['text'] for _, p, body, _ in calls['jiten'] if p == 'reader/parse']  # noqa: E731
        wait(lambda: len(parses()) > 1, 'the lines on Automatic')
        time.sleep(1.5)
        assert parses() == [[LINE], [SURE]], parses()
        print('on Automatic only the line with kana was sent')

        # WaniKani: 待つ is due, the lesson of 下人 is not done, 雨やみ is not taught.
        r = use(parse='offline', cards='wanikani', wanikaniToken='made-up-wanikani')
        c = coloured({'下人': 'new', '待っていた': 'due'})
        print('WaniKani:', c, '|', r['cards'], r['what'])
        assert all(v is None for k, v in c.items() if k not in ('下人', '待っていた')), c
        open_options('下人')
        card('Lesson not done yet')
        assert disabled() == [True, True]
        open_options('待っていた')
        text = card('Open on WaniKani')
        print('card:', text.replace('\n', ' | '))
        assert 'Add' not in text and disabled() == [False, False], text
        shot('wanikani-card.png')
        click(button('Wrong'))
        print('after the review:', card('Next review in').replace('\n', ' | '))
        assert disabled() == [True, True]
        coloured({'待っていた': 'known'})
        reviews = [body for _, p, body, _ in calls['wanikani'] if p == 'reviews']
        assert reviews == [{'review': {'assignment_id': 11, 'incorrect_meaning_answers': 0, 'incorrect_reading_answers': 1}}], reviews
        print('WaniKani was asked', [p.split('?')[0] for _, p, _, _ in calls['wanikani']])
        who = ev("chrome.runtime.sendMessage({ type: 'words-check', service: 'wanikani' })")
        assert who['result'] == 'Signed in as reader, level 5 (your plan opens levels 1–3).', who

        assert {a for *_, a in calls['jiten']} == {'ApiKey made-up-jiten'} and {a for *_, a in calls['wanikani']} == {'Bearer made-up-wanikani'}
        def reload():
            b.call('Page.reload', session_id=popup)
            wait(lambda: b.call('Runtime.evaluate', {'expression': "!!document.getElementById('wordsValue')?.textContent", 'returnByValue': True}, session_id=popup)['result'].get('value'), 'the popup')
            ev("document.getElementById('toWords').click()")
        reload()
        assert ev("['cardsKey', 'parseKey', 'ankiFields', 'jpdbDeckRow'].map(i => document.getElementById(i).hidden)") == [False, True, True, True]
        assert 'made-up' not in ev('document.documentElement.outerHTML') and ev("document.querySelector('#cardsKey input').value") == '••••••••'
        shot('popup-wanikani.png', popup)

        # The agreement. Lines come as the engine sends them: being spoken, finished, and ahead.
        def say(text, w=words):
            found = {text: w}
            for m in ({'type': 'SUBTITLE_UPDATE', 'isFinal': False, 'committed': text[:-1], 'partial': text[-1:]},
                      {'type': 'SUBTITLE_UPDATE', 'isFinal': True, 'finalized': text},
                      {'type': 'AHEAD_UPDATE', 'piece': 1, 'lines': [{'text': text, 's': 1, 'e': 2}]}):
                ev(f"chrome.runtime.sendMessage({json.dumps({**m, 'tabId': tab, 'words': found})}).then(() => 1, () => 1)")
            ev(f"chrome.runtime.sendMessage({{ type: 'words-parse', texts: [{json.dumps(text)}] }}).then(() => 1)")

        def store(**settings):
            ev(f"chrome.storage.local.set({{ wordsSettings: {json.dumps(settings)} }}).then(() => 1)")
            time.sleep(0.5)
            for c in calls.values():
                c.clear()

        def holding(name, *parts):
            return [c for c in calls[name] if any(p in json.dumps(c, ensure_ascii=False) for p in parts)]
        press = lambda i: (ev(f"document.getElementById('{i}').click()"), time.sleep(0.5))  # noqa: E731
        title = lambda: ev("document.getElementById('consent').hidden ? null : document.getElementById('consentTitle').textContent")  # noqa: E731
        word = next(w for w in words if w['spelling'] == '待つ')
        act = lambda kind, **k: ev(f"chrome.runtime.sendMessage({json.dumps({'type': kind, 'word': word, 'sentence': LINE, **k})})")  # noqa: E731
        for name in ('jpdb', 'jiten'):
            site = {'jpdb': 'jpdb.io', 'jiten': 'jiten.moe'}[name]
            key = {f'{name}Key': f'made-up-{name}'}
            # Chosen before the update: no agreement is stored.
            store(parse=name, cards='none', **key)
            say(LINE)
            time.sleep(2.5)
            assert not calls[name], calls[name]
            reload()
            assert title() == f'Subtitle lines will be sent to {site}', title()
            say(LINE)
            time.sleep(1.5)
            assert not calls[name], calls[name]
            press('consentYes')
            say(LINE)
            wait(lambda: holding(name, LINE), f'the line at {site}', timeout=5)
            # Two lines at once: the second waits a second. Changed back meanwhile, it must not go.
            say('雨。', [])
            ev("(() => { const s = document.getElementById('parseSelect'); s.value = 'offline'; s.dispatchEvent(new Event('change')); })()")
            time.sleep(0.2)
            n = len(calls[name])
            say('門の下。', [])
            time.sleep(3)
            assert len(calls[name]) == n and not holding(name, '門の下'), calls[name][n:]
            # Chosen again: asked again. "Use the built-in dictionary" sends nothing.
            ev(f"(() => {{ const s = document.getElementById('parseSelect'); s.value = '{name}'; s.dispatchEvent(new Event('change')); }})()")
            time.sleep(0.5)
            assert title(), 'asked again'
            say('羅生門。', [])
            press('consentNo')
            assert ev("chrome.storage.local.get('wordsSettings').then(r => [r.wordsSettings.parse, r.wordsSettings.agreed.parse])") == ['offline', None]
            time.sleep(1.5)
            assert not holding(name, '羅生門'), calls[name]

            # As the flashcard app.
            store(parse='offline', cards=name, **key)
            say(LINE)
            for kind, k in (('words-grade', {'value': 3}), ('words-add', {}), ('words-act', {'action': 'Never forget'})):
                r = act(kind, **k)
                assert not r['ok'] and 'needs your OK' in r['error'], r
            ev("chrome.runtime.sendMessage({ type: 'words-sync' }).then(() => 1)")
            time.sleep(1.5)
            assert not calls[name], calls[name]
            reload()
            assert site in title(), title()
            press('consentYes')
            ev("chrome.runtime.sendMessage({ type: 'words-sync' }).then(() => 1)")
            say(LINE)
            time.sleep(1.5)
            assert calls[name] and not holding(name, LINE), calls[name]  # the cards, and with jiten.moe the word numbers
            act('words-act', action='Never forget')
            assert holding(name, LINE) or name == 'jiten', calls[name]
            print(f'{site}: nothing sent before the agreement, nothing after changing back')
        # WaniKani and the built-in dictionary: never a line.
        store(parse='offline', cards='wanikani', wanikaniToken='made-up-wanikani')
        say(LINE)
        ev("chrome.runtime.sendMessage({ type: 'words-sync' }).then(() => 1)")
        time.sleep(1)
        assert calls['wanikani'] and not calls['jpdb'] and not calls['jiten'] and not holding('wanikani', LINE, '待つ', '下人'), calls

        b.call('Page.navigate', {'url': 'about:blank'}, session_id=page)  # its line would be asked for again
        protected_pages(b, ext, ev, store, holding, words)
        print('ALL SERVICE CHECKS PASSED')
    finally:
        chrome.close()
        tmp.cleanup()


if __name__ == '__main__':
    main()

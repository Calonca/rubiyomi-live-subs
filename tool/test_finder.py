#!/usr/bin/env python3
"""Checks the Japanese word finder in a headless Chrome of its own, and measures it.

Checks: the words of a caption are found, particles too, and a click opens their card, which says
how a word is inflected; Anki's colours come by word; dictionaries unpacked by earlier versions are
deleted, by the update itself and when the finder starts; settings of an earlier version, with another
finder and dictionary, change nothing (every address but this computer is blocked); a minute after
Stop the page with the dictionary is closed and its process is gone.
Prints the first and second load time and the memory. Takes about two minutes.

    python3 tool/test_finder.py [screenshot-dir]
"""
import base64
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from headless import HeadlessChrome, load_extension  # noqa: E402
from test_menu import EXT_DIR, OUT, serve, wait  # noqa: E402

LINE = '下人は雨やみを待っていた。食べさせられなかったんだよね。綺麗な花。'
WANT = ['下人', 'は', '雨やみ', 'を', '待っていた', '食べさせられなかった', 'んだ', 'よ', 'ね', '綺麗', 'な', '花']
ROOT = "document.getElementById('cohere-live-sub-host').shadowRoot"
FOLDERS = "navigator.storage.getDirectory().then((r) => r.getDirectoryHandle('rubiyomi-dict', { create: true }))"


def main():
    base = f'http://127.0.0.1:{serve()}'
    chrome = HeadlessChrome(extra_args=['--enable-unsafe-extension-debugging', '--window-size=1280,800', '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1'])
    try:
        b = chrome.browser_cdp()
        ext = load_extension(b, EXT_DIR, ['http://127.0.0.1/*'])

        def tab(url):
            t = b.call('Target.createTarget', {'url': url})['targetId']
            s = b.call('Target.attachToTarget', {'targetId': t, 'flatten': True})['sessionId']
            b.call('Emulation.setDeviceMetricsOverride', {'width': 1280 if url.startswith('http') else 340, 'height': 720, 'deviceScaleFactor': 1, 'mobile': False}, session_id=s)
            return t, s

        popup_target, popup = tab(f'chrome-extension://{ext}/popup.html')
        page_target, page = tab(base + '/')
        ev = lambda e: b.evaluate(e, session_id=popup)  # noqa: E731
        pev = lambda e: b.evaluate(e, session_id=page)  # noqa: E731
        wait(lambda: ev("document.readyState === 'complete' && !!chrome.runtime?.sendMessage"), 'the popup')
        wait(lambda: pev("document.readyState === 'complete'"), 'the page')

        def shot(name, session=page):
            with open(os.path.join(OUT, name), 'wb') as f:
                f.write(base64.b64decode(b.call('Page.captureScreenshot', {'format': 'png'}, session_id=session)['data']))

        offscreen = lambda: any(f'{ext}/offscreen.html' in t['url'] for t in b.call('Target.getTargets', {'filter': [{}]})['targetInfos'])  # noqa: E731
        processes = lambda: {p['id'] for p in b.call('SystemInfo.getProcessInfo')['processInfo'] if p['type'] == 'renderer'}  # noqa: E731
        folders = lambda: ev(f"{FOLDERS}.then(async (d) => {{ const n = []; for await (const [k] of d.entries()) n.push(k); return n; }})")  # noqa: E731

        # What versions before this one left there.
        def leave_old():
            ev(f"{FOLDERS}.then(async (d) => {{ for (const n of ['2.7.0-20250920_3.6.2_20261221', 'words_0000']) {{ const f = await (await d.getDirectoryHandle(n, {{ create: true }})).getFileHandle('jmdict.sqlite', {{ create: true }}); const w = await f.createWritable(); await w.write('old'); await w.close(); }} }}).then(() => 1)")
            assert len(folders()) >= 2
        leave_old()

        settings = {'cards': 'anki', 'finder': 'old', 'parse': 'jpdb', 'jpdbKey': 'made-up', 'agreed': {'parse': 'jpdb'},
                    'anki': {'url': base, 'key': '', 'deck': '日本語', 'noteType': 'Vocab', 'wordField': 'Word', 'readingField': 'Reading', 'meaningField': 'Meaning', 'sentenceField': 'Sentence'}}
        ev(f"chrome.storage.local.set({{ asrConfig: {{ lang: 'ja' }}, wordsSettings: {json.dumps(settings)} }}).then(() => 1)")
        b.call('Page.reload', session_id=popup)
        wait(lambda: ev("document.readyState === 'complete' && !!chrome.runtime?.sendMessage && !!document.body.dataset.home"), 'the popup again')
        r = ev("chrome.runtime.sendMessage({ type: 'words-sync' })")
        assert r['ok'], r
        tab_id = ev("chrome.tabs.query({}).then(ts => ts.find(t => t.title === 'Captions test').id)")
        ev(f"chrome.scripting.executeScript({{ target: {{ tabId: {tab_id} }}, files: ['japanese.js', 'words_ui.js', 'subs_cache.js', 'content.js'] }}).then(() => 1)")
        ev(f"chrome.tabs.sendMessage({tab_id}, {{ type: 'OVERLAY_SHOW', state: 'running' }}).then(() => 1, () => 1)")

        show = lambda text: ev(f"chrome.tabs.sendMessage({tab_id}, {{ type: 'SUBTITLE_UPDATE', isFinal: true, finalized: {json.dumps(text)}, isSpeech: false }}).then(() => 1, () => 1)")  # noqa: E731
        words = lambda: dict(pev(f"[...{ROOT}.querySelector('.cls-slot-bottom').querySelectorAll('.rw-word')].map(s => [s.textContent, s.dataset.state || null])"))  # noqa: E731
        ask = lambda kind: ev(f"chrome.runtime.sendMessage({{ type: 'OFFSCREEN_WORDS_{kind}' }})")  # noqa: E731
        CARD = "document.querySelector('.rubiyomi-word-card')?.shadowRoot.querySelector('.card')"

        def click(x, y):
            for kind in ('mouseMoved', 'mousePressed', 'mouseReleased'):
                b.call('Input.dispatchMouseEvent', {'type': kind, 'x': x, 'y': y, 'button': 'left', 'clickCount': 1}, session_id=page)

        def card(word, part, inflection):
            click(*pev(f"(() => {{ const r = [...{ROOT}.querySelectorAll('.rw-word')].find(s => s.textContent === {json.dumps(word)}).getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; }})()"))
            text = wait(lambda: (lambda t: t if t and part in t else None)(pev(f'{CARD}?.innerText')), f'"{part}" on the card of {word}', 15)
            chain = pev(f"{CARD}.querySelector('.chain')?.textContent || null")
            assert chain == inflection, (word, chain)
            assert pev(f"(() => {{ const e = {CARD}.querySelector('.chain'); return !e || e.scrollWidth <= e.clientWidth; }})()"), 'the line is cut'
            print('card:', text.replace('\n', ' | ')[:150])
            shot(f'finder-{word}.png')
            click(20, 20)
            wait(lambda: pev("!document.querySelector('.rubiyomi-word-card')"), 'the card to close')

        show(LINE)
        got = wait(lambda: (lambda w: w if w.get('下人') else None)(words()), 'the words', 20)
        assert list(got) == WANT, list(got)
        assert got['下人'] == 'learning' and got['待っていた'] == 'new', got
        first = ask('STATUS')['status']
        assert first['state'] == 'ready', first
        now = folders()
        assert len(now) == 1 and now[0].startswith('words_') and now != ['words_0000'], now
        print('found:', ' '.join(got), '| old dictionaries deleted')
        card('食べさせられなかった', 'to eat', 'causative › passive › negative › past')
        card('を', 'particle', None)
        card('な', 'be; is', 'before a noun')
        memory = ask('MEMORY')['bytes'] / 1e6

        # The words screen: nothing to choose or agree to for the dictionary.
        ev("document.getElementById('toWords').click()")
        wait(lambda: 'JMdict of 20' in ev("document.getElementById('dictStatus').textContent"), 'the dictionary in the settings')
        assert ev("document.getElementById('consent').hidden && document.getElementById('wordsError').hidden && document.getElementById('wordsValue').textContent === 'Anki'")
        print(ev("document.getElementById('dictStatus').textContent"))
        shot('finder-popup.png', popup)

        # A second start reads what is unpacked, and deletes old ones again.
        leave_old()
        ev('chrome.offscreen.closeDocument().then(() => 1)')
        wait(lambda: not offscreen(), 'the page with the dictionary to close')
        show('夜の門。')
        wait(lambda: '門' in words(), 'words after the second start', 20)
        again = ask('STATUS')['status']
        assert folders() == now, folders()
        # The service worker does it at an update, also for who never sees Japanese.
        leave_old()
        ev("import('./dict_store.js').then((m) => m.forgetOld()).then(() => 1)")
        assert folders() == now, folders()
        print(json.dumps({'first load ms': first['ms'], 'later load ms': again['ms'], 'WebAssembly memory MB': round(memory, 1)}))

        # Stop: nothing asks for words any more.
        ev("chrome.runtime.sendMessage({ type: 'STOP_CAPTURE' }).then(() => 1)")
        # An open popup keeps asking how the dictionary is, which counts as use.
        b.call('Target.closeTarget', {'targetId': popup_target})
        time.sleep(1)
        before = processes()
        t0 = time.time()
        assert offscreen()
        wait(lambda: not offscreen(), 'the page with the dictionary to close', 80)
        took = time.time() - t0
        assert took > 50, took
        wait(lambda: len(processes()) < len(before), 'its process to end', 15)
        print(f'closed {took:.0f} s after Stop, its process is gone')
    finally:
        chrome.close()


if __name__ == '__main__':
    main()

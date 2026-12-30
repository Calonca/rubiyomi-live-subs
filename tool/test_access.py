#!/usr/bin/env python3
"""What Chrome lets the extension contact: the flashcard apps are optional and asked for in the popup.

    python3 tool/test_access.py [folder for screenshots]

An update from a version that required the access keeps it. Without it, the popup says so with a button,
the settings stay, and nothing is asked before the click. A test cannot answer Chrome's own question:
chrome.permissions is replaced in the popup for that part. AnkiConnect over plain http is for this
computer only, and the sentence about the sound is there until the first Start.
"""
import base64
import http.server
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from headless import HeadlessChrome, load_extension  # noqa: E402
from test_menu import EXT_DIR, OUT, Handler, anki_calls, wait  # noqa: E402

HOSTS = ['http://127.0.0.1/*', 'http://localhost/*', 'https://jpdb.io/*']
FIELDS = {'deck': '日本語', 'noteType': 'Vocab', 'wordField': 'Word', 'readingField': '', 'meaningField': '', 'sentenceField': 'Sentence'}
# The answer of the user to Chrome's question, for the popup only.
ANSWER = """(() => { const p = chrome.permissions, has = p.contains.bind(p); window.asked = []; let given = false;
  p.contains = async (o) => given || has(o); p.request = async (o) => { asked.push(...o.origins); given = %s; return given; }; })()"""


def main():
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    anki = f'http://127.0.0.1:{srv.server_address[1]}'
    chrome = HeadlessChrome(extra_args=['--enable-unsafe-extension-debugging', '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1'])
    try:
        b = chrome.browser_cdp()
        ext = load_extension(b, EXT_DIR, HOSTS)
        target = b.call('Target.createTarget', {'url': f'chrome-extension://{ext}/popup.html'})['targetId']
        s = b.call('Target.attachToTarget', {'targetId': target, 'flatten': True})['sessionId']
        b.call('Emulation.setDeviceMetricsOverride', {'width': 340, 'height': 600, 'deviceScaleFactor': 1, 'mobile': False}, session_id=s)
        ev = lambda e: b.evaluate(e, session_id=s)  # noqa: E731
        shown = lambda i: ev(f"document.getElementById('{i}').checkVisibility() ? document.getElementById('{i}').textContent.trim() : null")  # noqa: E731
        click = lambda i: ev(f"document.getElementById('{i}').click()")  # noqa: E731
        value = lambda: ev("document.getElementById('wordsValue').textContent")  # noqa: E731
        has = lambda: ev(f"Promise.all({json.dumps(HOSTS)}.map((o) => chrome.permissions.contains({{ origins: [o] }})))")  # noqa: E731
        saved = lambda: ev("chrome.storage.local.get('wordsSettings').then((r) => r.wordsSettings)")  # noqa: E731

        def popup(words=None):
            if words:
                ev(f"chrome.storage.local.set({{ asrConfig: {{ lang: 'ja' }}, wordsSettings: {json.dumps(words)} }}).then(() => 1)")
            time.sleep(0.5)
            b.call('Page.reload', session_id=s)
            time.sleep(0.5)
            wait(lambda: b.call('Runtime.evaluate', {'expression': "!!document.getElementById('wordsValue')?.textContent && !!document.body.dataset.home", 'returnByValue': True}, session_id=s)['result'].get('value'), 'the popup')
            click('toWords')
            time.sleep(0.5)

        def shot(name):
            with open(os.path.join(OUT, name), 'wb') as f:
                f.write(base64.b64decode(b.call('Page.captureScreenshot', {'format': 'png'}, session_id=s)['data']))

        wait(lambda: ev("document.readyState === 'complete' && !!chrome.permissions"), 'the popup')
        manifest = ev('chrome.runtime.getManifest()')
        assert manifest['host_permissions'] == ['https://*.youtube.com/*'] and 'web_accessible_resources' not in manifest, manifest

        # An update keeps what the version before had: nothing is asked again.
        assert has() == [True] * 3, has()
        mine = {'cards': 'anki', 'agreed': {'cards': None}, 'anki': {'url': anki, 'key': '', **FIELDS}}
        popup(mine)
        wait(lambda: ev("document.getElementById('ankiDeckSelect').options.length > 2"), 'the decks')
        assert value() == 'Anki' and shown('access') is None and shown('ankiNote') == 'Words you add are saved in Anki with their subtitle line.'
        print('an update keeps the access')

        # Without it (a new installation, or taken back in Chrome): Anki.
        ev(f"chrome.permissions.remove({{ origins: {json.dumps(HOSTS)} }})")
        assert has() == [False] * 3
        time.sleep(1)
        anki_calls.clear()
        popup()
        assert value() == 'Needs your OK' and shown('accessText') == 'Chrome needs your permission to contact Anki on this computer. Your settings are kept.', shown('accessText')
        assert shown('accessBtn') == 'Allow' and not any(shown(i) for i in ('ankiConnection', 'ankiFields', 'syncBtn', 'wordsError'))
        assert saved() == mine and not anki_calls, anki_calls
        shot('access-anki.png')
        r = ev("chrome.runtime.sendMessage({ type: 'words-sync' })")
        assert r['error'] == 'Chrome needs your permission to contact Anki. Open the popup, then go to Words and flashcards.', r

        # Not allowed: the message stays. Allowed: on with the same settings.
        ev(ANSWER % 'false')
        click('accessBtn')
        time.sleep(0.5)
        assert ev('asked') == ['http://127.0.0.1/*'] and shown('accessBtn') and saved() == mine
        ev(ANSWER % 'true')
        click('accessBtn')
        wait(lambda: shown('access') is None and value() == 'Anki', 'the message to go')
        assert saved() == mine
        print('Anki: asked for at the click, the settings stay')

        # jpdb.io, as someone who used it before; and someone new, who has not saved a key.
        mine = {'cards': 'jpdb', 'agreed': {'cards': 'jpdb'}, 'jpdbKey': 'made-up', 'jpdbDeck': {'id': '1', 'name': 'Deck'}}
        popup(mine)
        assert value() == 'Needs your OK' and 'contact jpdb.io' in shown('accessText') and shown('jpdbDeckRow') is None and shown('cardsKey') is not None
        shot('access-jpdb.png')
        r = ev("chrome.runtime.sendMessage({ type: 'words-jpdb-decks' })")
        assert 'permission to contact jpdb.io' in r['error'], r
        ev(ANSWER % 'true')
        click('accessBtn')
        wait(lambda: shown('access') is None, 'the message to go')
        assert ev('asked') == ['https://jpdb.io/*'] and saved() == mine
        popup({'cards': 'jpdb', 'agreed': {'cards': 'jpdb'}})
        assert value() == 'jpdb.io' and shown('access') is None
        ev(ANSWER % 'true')
        ev("(() => { const i = document.querySelector('#cardsKey input'); i.value = 'new'; i.nextElementSibling.textContent = 'Save'; i.nextElementSibling.click(); })()")
        wait(lambda: saved().get('jpdbKey') == 'new', 'the key')
        assert ev('asked') == ['https://jpdb.io/*'] and shown('access') is None
        print('jpdb.io: asked for with the key, or at the click')

        # Anki on another computer: not over plain http.
        for url, told in (('http://192.168.1.5:8765', 'has to start with https://'), ('https://192.168.1.5:8765', "Anki isn't running"), ('', 'permission to contact Anki')):
            r = ev(f"chrome.runtime.sendMessage({{ type: 'words-anki', what: 'decks', url: {json.dumps(url)}, key: '' }})")
            assert told in r['error'], (url, r)
        popup({'cards': 'anki', 'anki': {'url': 'http://192.168.1.5:8765', 'key': '', **FIELDS}})
        wait(lambda: 'has to start with https://' in (shown('wordsError') or ''), 'the reason')
        assert shown('ankiConnection') and saved()['anki']['deck'] == '日本語'
        shot('access-remote.png')
        print('AnkiConnect: plain http only on this computer')

        # The sound: said until the first Start.
        # (This browser may have no WebGPU, so the first screen is put there by hand.)
        ev("document.querySelector('#words .back').click()")
        ev("document.body.dataset.home = 'ready'")
        assert shown('soundNote') == 'The sound of this tab becomes text on this computer. It is not recorded or sent.', shown('soundNote')
        shot('sound-note.png')
        click('startBtn')
        wait(lambda: ev("chrome.storage.local.get('startedOnce').then((r) => r.startedOnce)"), 'the first Start')
        popup()
        assert ev("document.getElementById('soundNote').hidden")
        assert ev("document.getElementById('localUrlBtn')") is None
        print('the sentence about the sound goes after the first Start')
        print('ALL ACCESS CHECKS PASSED')
    finally:
        chrome.close()


if __name__ == '__main__':
    main()

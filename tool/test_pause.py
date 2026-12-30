#!/usr/bin/env python3
"""Checks in a headless Chrome of its own that the video stands still while a word card is open, and
plays on afterwards only if the extension paused it.

Lines are sent as the engine sends them; a stand-in AnkiConnect answers for Anki. The player of the
test page plays and pauses on a click on the picture, as video sites do.

    python3 tool/test_pause.py [screenshot-dir]
Needs ffmpeg for the test video.
"""
import base64
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from headless import HeadlessChrome  # noqa: E402
import test_fullscreen  # noqa: E402
import test_menu  # noqa: E402
from test_menu import EXT_DIR, OUT, wait  # noqa: E402

LINE, NEXT = '一人の下人が、羅生門の下で雨やみを待っていた。', '広い門の下には、この男のほかに誰もいない。'
SHADOW = "document.getElementById('cohere-live-sub-host').shadowRoot"
CARD = "document.querySelector('.rubiyomi-word-card')?.shadowRoot"
FILES = ['japanese.js', 'words_ui.js', 'subs_cache.js', 'content.js']


def main():
    anki = f'http://127.0.0.1:{test_menu.serve()}'
    chrome = HeadlessChrome(extra_args=['--enable-unsafe-extension-debugging', '--window-size=1280,800'])
    try:
        t = test_fullscreen.Bench(chrome, test_fullscreen.serve(), EXT_DIR)
        fields = {'wordField': 'Word', 'readingField': 'Reading', 'meaningField': 'Meaning', 'sentenceField': 'Sentence'}
        settings = {'cards': 'anki', 'anki': {'url': anki, 'key': '', 'deck': '日本語', 'noteType': 'Vocab', **fields}}
        t.ext(f'chrome.storage.local.set({{ wordsSettings: {json.dumps(settings)} }}).then(() => 1)')
        t.open()
        t.page("""(() => { const v = document.getElementById('v'), b = document.createElement('button'), toggle = () => (v.paused ? v.play() : v.pause());
            b.id = 'play'; b.textContent = 'play'; document.body.append(b); b.onclick = v.onclick = toggle;
            v.playbackRate = 0.1; return 1; })()""")  # a slow run would reach the end of the clip: it starts again, and the lines heard before come back
        t.ext(f'chrome.scripting.executeScript({{ target: {{ tabId: {t.tab} }}, files: {json.dumps(FILES)} }}).then(() => 1)')
        send = lambda m: t.ext(f'chrome.tabs.sendMessage({t.tab}, {json.dumps(m)}).then(() => 1, () => 1)')  # noqa: E731
        say = lambda text, **more: send({'type': 'SUBTITLE_UPDATE', 'isFinal': True, 'finalized': text, **more})  # noqa: E731
        bottom = f"{SHADOW}.querySelector('.cls-slot-bottom .cls-line')"
        shown = lambda: t.page(f"{bottom}.classList.contains('cls-empty') ? '' : {bottom}.textContent")  # noqa: E731
        has_words = lambda: t.page(f"{bottom}.textContent === '{LINE}' && {bottom}.querySelectorAll('.rw-word').length > 5")  # noqa: E731
        paused = lambda: t.page("document.getElementById('v').paused")  # noqa: E731
        is_open = lambda: t.page(f'!!{CARD}')  # noqa: E731
        word = lambda text: t.click(f"[...{bottom}.querySelectorAll('.rw-word')].find((w) => w.textContent === '{text}')")  # noqa: E731
        outside = lambda: t.click("Object.assign(document.getElementById('outside') ?? document.body.appendChild(document.createElement('p')), { id: 'outside', textContent: 'text' })")  # noqa: E731

        def is_so(video_paused, card_open, what):
            """So it is, and so it stays."""
            now = lambda: {'paused': paused(), 'card': is_open(), 'line': shown(), 'at': t.page("document.getElementById('v').currentTime")}  # noqa: E731
            right = lambda: (paused(), is_open()) == (video_paused, card_open)  # noqa: E731
            deadline = time.time() + 10
            while not right():
                assert time.time() < deadline, (what, now())
                time.sleep(0.05)
            time.sleep(0.4)
            assert right(), (what, now())
            print('ok  ', what)

        def fresh(play=True):
            """A line on screen, no card, the video playing or paused by the viewer."""
            assert not is_open()
            t.page(f"(() => {{ const v = document.getElementById('v'); return {'v.play().then(() => 1)' if play else '(v.pause(), 1)'}; }})()")
            say(LINE)
            wait(lambda: shown() == LINE and has_words(), 'the words')

        send({'type': 'OVERLAY_SHOW', 'state': 'running'})
        # The first line waits for the dictionary, and can be gone from the screen (after 10 s) before its words come.
        # The first sync of the cards closes an open card.
        say(LINE)
        wait(has_words, 'the first words')
        wait(lambda: t.ext("chrome.storage.session.get('wordsSync').then((r) => !!r.wordsSync?.at)"), 'the cards')

        fresh()
        word('下人')
        is_so(True, True, 'a word pauses the video')
        say(NEXT)  # still from the sound before the pause
        send({'type': 'SUBTITLE_UPDATE', 'isFinal': False, 'committed': '', 'partial': '', 'isSpeech': False})
        word('待っていた')
        is_so(True, True, 'another word keeps it paused')
        t.b.call('Input.dispatchMouseEvent', {'type': 'mouseMoved', 'x': 5, 'y': 700}, session_id=t.tab_session)
        time.sleep(11)
        assert shown() == LINE, shown()
        print('ok   the line stays, also without the pointer')
        t.press('Escape')
        is_so(False, False, 'Escape plays on')
        assert shown() == NEXT, shown()
        print('ok   the line that came meanwhile follows')

        for what, close in (('the same word', lambda: word('下人')), ('the picture', lambda: t.click("document.getElementById('v')")),
                            ('the page', outside), ('the play button', lambda: t.click("document.getElementById('play')"))):
            fresh()
            word('下人')
            is_so(True, True, 'paused')
            close()
            is_so(False, False, f'a click on {what} plays on')

        fresh(play=False)
        word('下人')
        is_so(True, True, 'paused by the viewer before')
        t.press('Escape')
        is_so(True, False, 'it stays paused')

        fresh()
        word('下人')
        is_so(True, True, 'paused')
        t.press('k')
        is_so(False, True, 'the viewer plays it with the card open')
        t.press('k')
        is_so(True, True, 'and pauses it')
        t.press('Escape')
        is_so(True, False, 'it stays paused')

        fresh()
        word('下人')
        is_so(True, True, 'paused')
        t.press('ArrowRight')
        wait(lambda: not t.page("document.getElementById('v').seeking"), 'the clip to move')  # Chrome tells of it a little later
        t.press('Escape')
        is_so(True, False, 'moved by the viewer: it stays paused')

        fresh()
        word('羅生門')
        wait(is_open, 'the card')
        wait(lambda: t.page(f"!!{CARD}.querySelector('.flip')"), 'the card')
        t.click(f"{CARD}.querySelector('.flip')")
        add = f"[...{CARD}.querySelectorAll('.tile')].find((x) => x.textContent.startsWith('Add'))"
        wait(lambda: t.page(f'!!{add}'), 'the menu')
        with open(os.path.join(OUT, 'pause-menu.png'), 'wb') as f:
            f.write(base64.b64decode(t.b.call('Page.captureScreenshot', {'format': 'png'}, session_id=t.tab_session)['data']))
        t.click(add)
        wait(lambda: t.page(f"{CARD}.querySelector('.message')?.textContent") == 'Added.' and 'addNote' in test_menu.anki_calls, 'the card in Anki')
        is_so(True, True, 'adding a card leaves it paused')
        send({'type': 'OVERLAY_HIDE'})
        is_so(False, False, 'Stop closes the card and plays on')
        assert t.page(f"{SHADOW}.querySelector('.cls-root').classList.contains('cls-hidden')")
        send({'type': 'OVERLAY_SHOW', 'state': 'running'})

        t.ext("chrome.storage.local.set({ asrConfig: { lang: 'ja', pauseOnWord: false } }).then(() => 1)")
        fresh()
        word('下人')
        is_so(False, True, 'with the setting off it plays on')
        print('ALL CHECKS PASSED')
    finally:
        chrome.close()


if __name__ == '__main__':
    main()

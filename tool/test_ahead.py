#!/usr/bin/env python3
"""Headless check of look-ahead from the page's media buffers (ahead_hook.js, ahead_tap.js, ahead.js).

A test page plays a video through Media Source Extensions, with separate audio and video
buffers appended in small pieces as a streaming player does. Its audio is silence with
440 Hz bursts at known times. The test checks that:
  - the tap keeps the audio buffer, drops the video one, and splits frames with media times
    (WebM/Opus with the hook injected late, after the init segment; fMP4/AAC from the start);
  - ahead.js decodes and resamples them and, with a stand-in engine that reports each burst
    as a line, places the lines at the burst times;
  - those lines reach the page: the bar's tip 'N s ready ahead' and one synced line;
  - videos with copy protection (Chrome's own Clear Key, picture encrypted, sound not) get none of
    this, what was made before the first sign of it is dropped, and they still play.

    python3 tool/test_ahead.py [screenshot-dir]
Needs ffmpeg for the test media.
"""

import base64
import hashlib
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
OUT = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix='rubiyomi-ahead-shots-')
os.makedirs(OUT, exist_ok=True)

DUR = 40
KEY = hashlib.md5(b'key').hexdigest()
KEY_ID = hashlib.md5(b'key id').hexdigest()
BURSTS = [(t, t + 0.5) for t in range(6, DUR - 2, 6)]  # 6.0-6.5, 12.0-12.5, ...

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Ahead test</title>
<style>body{margin:0;background:#111}video{display:block;margin:40px auto;width:1120px;height:630px}</style>
</head><body><video id="v" muted></video><script>
const q = new URLSearchParams(location.search);
const fmt = q.get('fmt');
// Every page asks for a key system, as sites do that only look what the browser can play.
const config = [{ initDataTypes: ['keyids', 'cenc'], videoCapabilities: [{ contentType: 'video/mp4; codecs="avc1.42E01E"' }] }];
const keySystem = navigator.requestMediaKeySystemAccess('org.w3.clearkey', config).then((a) => a.createMediaKeys());
async function useKeys(v) {
  const keys = await keySystem;
  const session = keys.createSession();
  session.addEventListener('message', () => session.update(new TextEncoder().encode(JSON.stringify({ keys: [{ kty: 'oct', kid: 'KEY_ID', k: 'KEY' }] }))));
  await v.setMediaKeys(keys);
  await session.generateRequest('keyids', new TextEncoder().encode(JSON.stringify({ kids: ['KEY_ID'] })));
}
window.seen = [];
window.addEventListener('message', (e) => { if (e.data.__rubiyomiTap) window.seen.push(e.data.__rubiyomiTap.kind); });
if (fmt === 'file') {
  const v = document.getElementById('v'); v.src = '/file.webm'; v.play().catch(() => {});
  (q.get('eme') ? useKeys(v) : Promise.resolve()).then(() => { window.fed = true; });
} else {
const types = fmt === 'webm'
  ? { a: 'audio/webm; codecs="opus"', v: 'video/webm; codecs="vp8"' }
  : { a: 'audio/mp4; codecs="mp4a.40.2"', v: 'video/mp4; codecs="avc1.42E01E"' };
window.go = q.get('wait') !== '1';
const v = document.getElementById('v');
const ms = new MediaSource();
v.src = URL.createObjectURL(ms);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
ms.addEventListener('sourceopen', async () => {
  while (!window.go) await sleep(50);
  await keySystem;
  if (q.get('eme') === 'first') await useKeys(v);
  if (q.get('eme') === 'late') v.addEventListener('encrypted', () => useKeys(v), { once: true });
  const [a, vid] = await Promise.all(['a', 'v'].map((k) => fetch('/' + fmt + '_' + k).then((r) => r.arrayBuffer())));
  const sa = ms.addSourceBuffer(types.a);
  const sv = ms.addSourceBuffer(types.v);
  if (q.get('eme')) ms.duration = 40; // known from the start, as at a player with the length in its list
  const feed = async (sb, buf, step, pause, from = 0, to = buf.byteLength) => {
    for (let p = from; p < to; p += step) {
      sb.appendBuffer(buf.slice(p, Math.min(to, p + step)));
      await new Promise((r) => sb.addEventListener('updateend', r, { once: true }));
      await sleep(pause);
    }
  };
  const cluster = (u8, from) => { for (let i = from; i + 4 < u8.length; i++) if (u8[i] === 0x1f && u8[i + 1] === 0x43 && u8[i + 2] === 0xb6 && u8[i + 3] === 0x75) return i; return -1; };
  const feedAudio = async () => {
    if (!q.get('seektest')) return feed(sa, a, 4096, 80);
    // A seek as YouTube does it: an append cut short mid-cluster, abort(), then the stream
    // again from a later cluster.
    const u = new Uint8Array(a);
    const cut = cluster(u, Math.floor(u.length * 0.4));
    await feed(sa, a, 4096, 80, 0, cut + 1500);
    sa.abort();
    window.aborted = true;
    await feed(sa, a, 4096, 80, cluster(u, Math.floor(u.length * 0.7)));
  };
  const feedVideo = async () => {
    if (!q.get('eme')) return feed(sv, vid, 16384, 30);
    // The encrypted picture. 'late': it follows 20 s that are not encrypted.
    if (q.get('eme') === 'late') {
      sv.appendWindowEnd = 20;
      await feed(sv, vid, 16384, 1);
      window.clearFed = true;
      while (!window.goOn) await sleep(50);
      sv.appendWindowEnd = Infinity;
      sv.appendWindowStart = 20;
    }
    await feed(sv, await fetch('/mp4_e').then((r) => r.arrayBuffer()), 16384, 1);
  };
  await Promise.all([feedAudio(), feedVideo()]);
  ms.endOfStream();
  window.fed = true;
});
v.play().catch(() => {});
}
</script></body></html>"""
for name, value in (('KEY_ID', KEY_ID), ('KEY', KEY)):
    PAGE = PAGE.replace(f"'{name}'", "'" + base64.urlsafe_b64encode(bytes.fromhex(value)).decode().rstrip('=') + "'")


def make_media():
    d = tempfile.mkdtemp(prefix='ahead-test-')
    expr = '+'.join(f'between(t,{s},{e})' for s, e in BURSTS)
    audio = ['-f', 'lavfi', '-i', f"aevalsrc='0.5*sin(2*PI*440*t)*({expr})':s=48000:d={DUR}"]
    video = ['-f', 'lavfi', '-i', f'testsrc=size=320x180:rate=15:d={DUR}']
    files = {
        'webm_a': audio + ['-c:a', 'libopus', '-f', 'webm'],
        'webm_v': video + ['-c:v', 'libvpx', '-b:v', '100k', '-f', 'webm'],
        'mp4_a': audio + ['-c:a', 'aac', '-ar', '44100', '-movflags', 'frag_keyframe+empty_moov+default_base_moof', '-frag_duration', '2000000', '-f', 'mp4'],
        'file.webm': audio[:4] + video[:4] + ['-map', '0:a', '-map', '1:v', '-c:a', 'libopus', '-c:v', 'libvpx', '-b:v', '100k', '-f', 'webm'],
        'mp4_v': video + ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-profile:v', 'baseline', '-g', '30', '-movflags', 'frag_keyframe+empty_moov+default_base_moof', '-f', 'mp4'],
    }
    # In one fragment: ffmpeg 8.0 writes the first one's encryption table into all, and Chrome refuses the video.
    files['mp4_e'] = files['mp4_v'][:-2] + ['-movflags', 'empty_moov+default_base_moof', '-frag_duration', f'{DUR}000000', '-encryption_scheme', 'cenc-aes-ctr', '-encryption_key', KEY, '-encryption_kid', KEY_ID, '-f', 'mp4']
    out = {}
    for name, args in files.items():
        path = os.path.join(d, name)
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-y'] + args + [path], check=True)
        with open(path, 'rb') as f:
            out['/' + name] = f.read()
    # What makes Chrome send the page the 'encrypted' event: the key's number, in a box of its own.
    pssh = bytes.fromhex('01000000' '1077efecc0b24d02ace33c1e52e2fb4b' '00000001' + KEY_ID + '00000000')
    pssh = (len(pssh) + 8).to_bytes(4, 'big') + b'pssh' + pssh
    e = out['/mp4_e']
    moov = e.index(b'moov') - 4
    size = int.from_bytes(e[moov:moov + 4], 'big')
    out['/mp4_e'] = e[:moov] + (size + len(pssh)).to_bytes(4, 'big') + e[moov + 4:moov + size] + pssh + e[moov + size:]
    return out


def serve(media):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            path = self.path.split('?')[0]
            data, kind = (media[path], 'video/webm') if path in media else (PAGE.encode(), 'text/html; charset=utf-8')
            rng = self.headers.get('Range')
            if rng and path in media:
                a, _, b = rng.split('=')[1].partition('-')
                a, b = int(a), (int(b) if b else len(data) - 1)
                self.send_response(206)
                self.send_header('Content-Range', f'bytes {a}-{b}/{len(data)}')
                data = data[a:b + 1]
            else:
                self.send_response(200)
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv.server_address[1]


def wait(fn, what, timeout=40, every=0.1):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = fn()
        if last:
            return last
        time.sleep(every)
    raise AssertionError(f'timed out waiting for {what} (last: {last!r})')


# A stand-in engine for ahead.js: reports every burst of sound as one finished line, with its
# start and end in stream seconds (as the real engine's finalized segments).
FAKE_RUN = """(async (msgs) => {
  const { AheadStream } = await import('./ahead.js');
  const updates = [];
  const fork = async () => {
    return {
      async transcribePiece(pcm, start) {
        const segments = [];
        let on = null, quiet = 0;
        for (let i = 0; i + 160 <= pcm.length; i += 160) {
          let e = 0; for (let k = 0; k < 160; k++) e += pcm[i + k] * pcm[i + k];
          const loud = Math.sqrt(e / 160) > 0.05, t = (start + i) / 16000;
          if (loud) { if (on == null) on = t; quiet = 0; }
          else if (on != null && ++quiet > 5) { segments.push({ start: on, end: t - 0.05, text: 'beep' }); on = null; }
        }
        return { segments, tokens: segments.length };
      },
      async destroy() {},
    };
  };
  const a = new AheadStream({ fork, liveBusy: () => false, onUpdate: (u) => updates.push(u) });
  for (const m of msgs) a.push(m);
  const t0 = Date.now();
  while (Date.now() - t0 < 15000) {
    await new Promise((r) => setTimeout(r, 200));
    const last = updates[updates.length - 1];
    if (last && last.heardTo > %(until)s) break;
  }
  return updates;
})"""


def check_lines(b, ext_id, run_js, msgs, tol_s, tol_e, gaps=()):
    # ahead.js in an extension page, with the stand-in engine.
    popup = b.call('Target.createTarget', {'url': f'chrome-extension://{ext_id}/popup.html'})['targetId']
    ps = b.call('Target.attachToTarget', {'targetId': popup, 'flatten': True})['sessionId']
    time.sleep(1)
    r = b.call('Runtime.evaluate', {'expression': f'({run_js % {"until": BURSTS[-1][1]}})({json.dumps(msgs)})', 'returnByValue': True, 'awaitPromise': True, 'timeout': 60000}, session_id=ps)
    if 'exceptionDetails' in r:
        raise RuntimeError(r['exceptionDetails'])
    updates = r['result']['value']
    b.call('Target.closeTarget', {'targetId': popup})
    # Every update carries its whole piece so far: the last one of each piece counts.
    lines = [l for u in {u['piece']: u for u in updates}.values() for l in u['lines']]
    print('lines:', [(round(l['s'], 3), round(l['e'], 3)) for l in lines], '| heard', round(updates[-1]['from'], 2), '..', round(updates[-1]['heardTo'], 2))
    first = min(u['from'] for u in updates)
    expect = [(s, e) for s, e in BURSTS if s > first + 0.3 and not any(a - 0.3 < e and s < b + 0.3 for a, b in gaps)]
    assert len(lines) == len(expect) and len(expect) >= 4, (lines, expect)
    for l, (s, e) in zip(lines, expect):
        assert abs(l['s'] - s) < tol_s and abs(l['e'] - e) < tol_e, (l, s, e)
    return lines, updates


HOOK_SRC = open(os.path.join(EXT_DIR, 'ahead_hook.js'), encoding='utf-8').read()


class open_page:
    """A tab with the test page, and what the test needs to talk to it."""

    def __init__(self, b, ext_id, url, hook_first):
        self.b = b
        self.target = b.call('Target.createTarget', {'url': 'about:blank'})['targetId']
        self.page = page = b.call('Target.attachToTarget', {'targetId': self.target, 'flatten': True})['sessionId']
        self.url = url
        b.call('Page.enable', session_id=page)
        if hook_first:
            # As the YouTube registration does: the hook from document start, in the page's world.
            b.call('Page.addScriptToEvaluateOnNewDocument', {'source': HOOK_SRC}, session_id=page)
        b.call('Page.navigate', {'url': url}, session_id=page)
        b.call('Emulation.setDeviceMetricsOverride', {'width': 1280, 'height': 720, 'deviceScaleFactor': 1, 'mobile': False}, session_id=page)
        sw_t = wait(lambda: next((t for t in b.call('Target.getTargets')['targetInfos'] if t['type'] == 'service_worker' and ext_id in t['url']), None), 'worker')
        self.sw = b.call('Target.attachToTarget', {'targetId': sw_t['targetId'], 'flatten': True})['sessionId']
        wait(lambda: b.call('Runtime.evaluate', {'expression': "typeof chrome !== 'undefined' && !!chrome.storage", 'returnByValue': True}, session_id=self.sw).get('result', {}).get('value'), 'the extension worker')

    def pev(self, expr):
        return self.b.evaluate(expr, session_id=self.page)

    def ev(self, expr):
        return self.b.evaluate(expr, session_id=self.sw)

    def iev(self, expr):
        r = self.b.call('Runtime.evaluate', {'expression': expr, 'contextId': self.ctx, 'returnByValue': True, 'awaitPromise': True}, session_id=self.page)
        if 'exceptionDetails' in r:
            raise RuntimeError(r['exceptionDetails'])
        return r['result'].get('value')

    def send(self, msg):
        return self.ev(f'chrome.tabs.sendMessage({self.tab}, {json.dumps(msg)}).then(() => true, () => true)')

    def inject(self, hook):
        # As background.js does on Start.
        b, page = self.b, self.page
        self.tab = self.ev(f"chrome.tabs.query({{}}).then(ts => ts.filter(t => (t.url || t.pendingUrl) === {json.dumps(self.url)}).pop().id)")
        self.ev(f"chrome.scripting.executeScript({{ target: {{ tabId: {self.tab} }}, files: ['japanese.js', 'words_ui.js', 'subs_cache.js', 'ahead_tap.js', 'ahead_file.js', 'content.js'] }}).then(() => true)")
        b.call('Runtime.enable', session_id=page)
        self.ctx = wait(lambda: next((e['params']['context']['id'] for e in reversed(b.events)
                                      if e.get('method') == 'Runtime.executionContextCreated' and e.get('sessionId') == page
                                      and e['params']['context'].get('name') == 'Rubiyomi Live Subs'), None), 'the isolated world')
        # Keep what the page sends (the service worker refuses it: no capture runs in this test).
        self.iev("""(() => { window.__sent = []; const o = chrome.runtime.sendMessage.bind(chrome.runtime);
              chrome.runtime.sendMessage = (m, ...a) => { if (m && /^(AHEAD_(AUDIO|PCM|RESET)|ASR_CONTROL)$/.test(m.type)) window.__sent.push(m); return o(m, ...a); }; return true; })()""")
        if hook:
            self.ev(f"chrome.scripting.executeScript({{ target: {{ tabId: {self.tab} }}, files: ['ahead_hook.js'], world: 'MAIN' }}).then(() => true)")


STATUS_JS = "document.getElementById('cohere-live-sub-host').shadowRoot.querySelector('.cls-status-text')?.title"
LABEL_JS = "document.getElementById('cohere-live-sub-host').shadowRoot.querySelector('.cls-status-text')?.textContent"
LINES_JS = """(() => { const r = document.getElementById('cohere-live-sub-host').shadowRoot;
    return [...r.querySelectorAll('.cls-line')].filter(l => !l.classList.contains('cls-empty')).map(l => l.textContent); })()"""


def run_protected(b, base, ext_id, fmt, eme):
    # A video with copy protection and a sound track that is not encrypted.
    print('--- copy protection: ' + ('plain file' if fmt == 'file' else 'keys first, then the sound' if eme == 'first' else '20 s without it, then the encrypted picture'))
    p = open_page(b, ext_id, f'{base}/?fmt={fmt}&eme={eme}', hook_first=fmt != 'file')
    if fmt == 'file' or eme == 'first':
        wait(lambda: p.pev('window.fed === true'), 'the page to load everything')
    else:
        wait(lambda: p.pev('window.clearFed === true'), 'the first 20 s')
    p.inject(hook=fmt == 'file')
    p.send({'type': 'OVERLAY_SHOW', 'state': 'running'})
    update = {'type': 'AHEAD_UPDATE', 'lines': [{'text': 'ahead line', 's': 0, 'e': 19}], 'from': 0, 'heardTo': 19}
    if eme == 'late':
        # Look-ahead runs, and one of its lines is on screen.
        wait(lambda: p.iev("window.__sent.some(m => m.type === 'AHEAD_AUDIO')"), 'look-ahead before the first sign of protection')
        wait(lambda: p.iev('window.__rubiyomiSubs.state().key'), 'the video to be known')
        p.send(update)
        wait(lambda: p.pev(LINES_JS) == ['ahead line'], 'a line from look-ahead')
        assert p.iev('window.__rubiyomiAheadTap.isProtected()') is False
        p.pev('window.goOn = true')
    wait(lambda: p.iev('window.__rubiyomiAheadTap.isProtected()'), 'the first sign of protection')
    at = p.iev('window.__sent.length')
    if eme == 'late':
        assert p.pev(LINES_JS) == [], p.pev(LINES_JS)
        wait(lambda: p.pev('window.fed === true'), 'all appends')
    # An update already on its way must not come back, and stopping and starting changes nothing.
    p.send(update)
    p.send({'type': 'OVERLAY_HIDE'})
    p.send({'type': 'OVERLAY_SHOW', 'state': 'running'})
    p.send(update)
    time.sleep(2)
    p.send({'type': 'SUBTITLE_UPDATE', 'committed': 'live line', 'partial': '', 'isFinal': False, 'isSpeech': True})
    wait(lambda: p.pev(LINES_JS) == ['live line'], 'the live line')
    subs = p.iev('window.__rubiyomiSubs.state()')
    types = p.iev('window.__sent.map(m => m.type)')
    seen = p.pev('window.seen')
    print('sent to the engine:', {t: types.count(t) for t in types}, '| kept lines:', len(subs['lines']), '| mode:', subs['mode'])
    assert subs['mode'] == 'live' and not subs['ahead'] and not any(l.get('ahead') for l in subs['lines']) and subs['covered'] == [], subs
    assert not any(t in ('AHEAD_AUDIO', 'AHEAD_PCM') for t in types[at if eme == 'late' else 0:]), types
    assert p.iev('window.__rubiyomiAheadTap.state()') == [] and p.iev('window.__rubiyomiAheadFile.state()') is None
    assert 'data' not in (seen[seen.index('protected'):] if 'protected' in seen else seen), seen
    if eme == 'late':
        control = p.iev("window.__sent.filter(m => m.type === 'ASR_CONTROL' && 'hold' in m).pop()")
        assert control['hold'] is False, control
    else:
        # It plays as without the extension: the picture is decrypted.
        t = p.pev("document.getElementById('v').currentTime")
        wait(lambda: p.pev("document.getElementById('v').currentTime") > t + 0.5, 'the video to play on')
        assert p.pev("(() => { const v = document.getElementById('v'); return !v.error && !!v.mediaKeys && v.getVideoPlaybackQuality().totalVideoFrames > 10; })()")
        # The bar says why, and lines heard live are kept: they come back after going back.
        note = 'Copy-protected video: look-ahead is off.'
        assert p.pev(LABEL_JS) == 'Live' and p.pev(STATUS_JS).endswith(note), p.pev(STATUS_JS)
        p.pev("document.getElementById('v').currentTime = 10; document.getElementById('v').play().then(() => 1)")
        time.sleep(4)
        now, at = p.pev("[Date.now(), document.getElementById('v').currentTime]")
        p.send({'type': 'SUBTITLE_UPDATE', 'isFinal': True, 'finalized': 'heard live', 'segments': [{'text': 'heard live', 'startWall': now - 3000, 'endWall': now - 1000}], 'audioWall': now})
        time.sleep(0.5)
        p.pev(f"document.getElementById('v').currentTime = {at - 2.8}")
        wait(lambda: p.pev(LINES_JS) == ['heard live'], 'the line heard live, after going back')
        wait(lambda: p.pev(LABEL_JS) == 'Cached', 'the bar to say so', timeout=3)
        assert p.pev(STATUS_JS) == f'Ready. {note}', p.pev(STATUS_JS)
        print('going back: the line heard live comes back,', p.pev(LABEL_JS), '|', p.pev(STATUS_JS))
    b.call('Target.closeTarget', {'targetId': p.target})


def run_format(b, base, ext_id, fmt, late, mode=''):
    print(f'--- {fmt} ' + ('(plain file, hidden player at 3x)' if fmt == 'file' else
                         '(hook from document start, page buffered before Start)' if mode == 'pre' else
                         '(hook from document start, a seek: append cut short, abort(), jump)' if mode == 'seek' else
                         '(hook after the init segment)' if late else '(hook from the start)'))
    url = f'{base}/?fmt={fmt}' + ('' if late or mode else '&wait=1') + ('&seektest=1&wait=1' if mode == 'seek' else '')
    p = open_page(b, ext_id, url, hook_first=bool(mode))
    target, page, pev = p.target, p.page, p.pev
    if late:
        wait(lambda: pev("!!document.getElementById('v') && document.getElementById('v').buffered.length > 0"), 'the first appends')
    if mode == 'pre':
        wait(lambda: pev('window.fed === true'), 'the page to buffer everything before Start', timeout=60)
    if fmt == 'file':
        pev("document.getElementById('v').playbackRate = 1")
    p.inject(hook=not mode)
    iev, send = p.iev, p.send
    send({'type': 'OVERLAY_SHOW', 'state': 'running'})
    pev('window.go = true')
    wait(lambda: pev('window.fed === true'), 'all appends', timeout=60)
    time.sleep(1)
    if fmt == 'file':
        # The hidden player runs ahead at 3x until the end of the file.
        hp = wait(lambda: (lambda h: h if h and h['t'] > DUR - 1 else None)(iev('window.__rubiyomiAheadFile.state()')), 'the hidden player to reach the end', timeout=40)
        played = pev("document.getElementById('v').currentTime")
        print('hidden player:', {k: hp[k] for k in ('rate', 't')}, '| visible player at', round(played, 1))
        assert hp['rate'] == 3 and played < DUR / 2, (hp, played)
        time.sleep(1)
        msgs = iev("window.__sent.filter(m => m.type === 'AHEAD_PCM')")
        print('sent:', len(msgs), 'PCM messages, media', round(msgs[0]['t'], 2), '..', round(msgs[-1]['t'], 2))
        run_js = FAKE_RUN.replace('for (const m of msgs) a.push(m);', 'for (const m of msgs) a.pushPcm(m.t, m.pcm);')
        check_lines(b, ext_id, run_js, msgs, tol_s=0.08, tol_e=0.15)
        b.call('Target.closeTarget', {'targetId': target})
        return
    tap = iev('window.__rubiyomiAheadTap.state()')
    msgs = iev("window.__sent.filter(m => m.type === 'AHEAD_AUDIO')")
    frames = [f for m in msgs for f in m['frames']]
    print('buffers:', tap)
    print('sent:', len(msgs), 'batches,', len(frames), 'frames, media', round(frames[0][0], 3), '..', round(frames[-1][0], 3), '| codec', msgs[0]['codec'], msgs[0]['sampleRate'], 'Hz', msgs[0]['channels'], 'ch')
    kinds = sorted(x['kind'] for x in tap)
    # With the hook there from the start, video buffers are never handed over at all.
    assert kinds == ['audio', 'video'] or (mode == 'pre' and kinds == ['audio']), tap
    assert frames[-1][0] > DUR - 2, frames[-1]
    if mode == 'pre':
        assert frames[0][0] < 0.5, ('look-ahead should start from what was buffered before Start', frames[0][0])
    if mode == 'seek':
        times = [f[0] for f in frames]
        jumps = [(round(x, 2), round(y, 2)) for x, y in zip(times, times[1:]) if y - x > 1]
        print('jump in the frames (seek):', jumps)
        assert len(jumps) == 1 and jumps[0][1] > DUR * 0.6, jumps
        lines, _ = check_lines(b, ext_id, FAKE_RUN, msgs, tol_s=0.03, tol_e=0.1, gaps=jumps)
        b.call('Target.closeTarget', {'targetId': target})
        return

    lines, updates = check_lines(b, ext_id, FAKE_RUN, msgs, tol_s=0.03, tol_e=0.1)

    # The page: lines from ahead, played as one synced line, the bar's tip.
    assert iev('window.__rubiyomiAheadTap.isProtected()') is False
    send({'type': 'AHEAD_UPDATE', 'lines': [{'text': f'ahead line {i}', 's': l['s'], 'e': l['e']} for i, l in enumerate(lines)],
          'from': updates[-1]['from'], 'heardTo': updates[-1]['heardTo']})
    start = lines[1]['s']
    # The page itself notes when the line appears: asking from here takes up to 0.2 s longer.
    pev(f"""(() => {{ const v = document.getElementById('v');
        new MutationObserver((_, o) => {{ if ({LINES_JS}.join() === 'ahead line 1') {{ window.shownAt = v.currentTime; o.disconnect(); }} }})
          .observe(document.getElementById('cohere-live-sub-host').shadowRoot, {{ childList: true, subtree: true, characterData: true, attributes: true }});
        v.currentTime = {start - 1.0}; v.play(); }})()""")
    st = wait(lambda: (lambda t: t if t and t.endswith(' s ready ahead') else None)(pev(STATUS_JS)), 'the Ahead status')
    assert pev(LABEL_JS) == 'Look-ahead', pev(LABEL_JS)
    shown = wait(lambda: (lambda ls: ls if ls == ['ahead line 1'] else None)(pev(LINES_JS)), 'the synced line')
    at = pev('window.shownAt')
    print('status:', st, '| on screen:', shown, 'at', round(at, 2), '(line starts', round(start, 2), ', shown 0.1 s early)')
    assert start - 0.1 - 0.05 <= at <= start - 0.1 + 0.2, at
    data = b.call('Page.captureScreenshot', {'format': 'png'}, session_id=page)['data']
    with open(os.path.join(OUT, f'ahead-{fmt}.png'), 'wb') as f:
        f.write(base64.b64decode(data))
    b.call('Target.closeTarget', {'targetId': target})


def main():
    port = serve(make_media())
    base = f'http://127.0.0.1:{port}'
    chrome = HeadlessChrome(extra_args=['--enable-unsafe-extension-debugging', '--window-size=1280,800'])
    try:
        b = chrome.browser_cdp()
        ext_id = load_extension(b, EXT_DIR, ['http://127.0.0.1/*'])
        run_format(b, base, ext_id, 'webm', late=True)
        run_format(b, base, ext_id, 'mp4', late=False)
        run_format(b, base, ext_id, 'file', late=True)
        run_format(b, base, ext_id, 'webm', late=False, mode='pre')
        run_format(b, base, ext_id, 'webm', late=False, mode='seek')
        run_protected(b, base, ext_id, 'mp4', 'first')
        run_protected(b, base, ext_id, 'mp4', 'late')
        run_protected(b, base, ext_id, 'file', 'first')
        print('ALL AHEAD CHECKS PASSED')
    finally:
        chrome.close()


if __name__ == '__main__':
    main()

"""A headless Chrome of its own over the DevTools protocol: temporary profile, never yours, muted.

CHROME sets the command (for example CHROME=chromium); otherwise an installed Chrome or
Chromium is used, or Chrome from Flathub.
"""
import base64
import json
import os
import re
import shlex
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ----------------------------- Minimal Stdlib CDP WebSocket Client -----------------------------

class SimpleWebSocket:
    """Minimal RFC 6455 text WebSocket client over stdlib socket for Chrome DevTools Protocol."""

    def __init__(self, ws_url, timeout=20.0):
        parsed = urllib.parse.urlparse(ws_url)
        host = parsed.hostname or '127.0.0.1'
        port = parsed.port or 80
        path = parsed.path or '/'
        if parsed.query:
            path += '?' + parsed.query

        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)

        key = base64.b64encode(os.urandom(16)).decode('ascii')
        req = (
            f'GET {path} HTTP/1.1\r\n'
            f'Host: {host}:{port}\r\n'
            f'Upgrade: websocket\r\n'
            f'Connection: Upgrade\r\n'
            f'Sec-WebSocket-Key: {key}\r\n'
            f'Sec-WebSocket-Version: 13\r\n\r\n'
        )
        self.sock.sendall(req.encode('ascii'))

        buf = b''
        while b'\r\n\r\n' not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError('WebSocket handshake failed: EOF')
            buf += chunk
        header, self._leftover = buf.split(b'\r\n\r\n', 1)
        first_line = header.split(b'\r\n', 1)[0].decode('latin1')
        if '101' not in first_line:
            raise RuntimeError(f'WebSocket handshake rejected: {first_line}')

    def _recv_exact(self, n):
        out = bytearray()
        if self._leftover:
            take = min(n, len(self._leftover))
            out.extend(self._leftover[:take])
            self._leftover = self._leftover[take:]
        while len(out) < n:
            chunk = self.sock.recv(n - len(out))
            if not chunk:
                raise RuntimeError('WebSocket closed unexpectedly')
            out.extend(chunk)
        return bytes(out)

    def send_text(self, text):
        payload = text.encode('utf-8')
        mask = os.urandom(4)
        length = len(payload)
        header = bytearray([0x81])
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack('!H', length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack('!Q', length))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def recv_text(self):
        chunks = []
        while True:
            b1, b2 = self._recv_exact(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack('!H', self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack('!Q', self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else None
            data = self._recv_exact(length)
            if mask:
                data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
            if opcode == 0x8:  # Close
                raise RuntimeError('WebSocket closed by remote')
            if opcode == 0x9:  # Ping -> Pong
                self._send_pong(data)
                continue
            if opcode == 0xA:  # Pong
                continue
            chunks.append(data)
            if fin:
                return b''.join(chunks).decode('utf-8')

    def _send_pong(self, payload):
        mask = os.urandom(4)
        hdr = bytes([0x8A, 0x80 | len(payload)]) + mask
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(hdr + masked)

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


class CDPClient:
    def __init__(self, ws_url, timeout=25.0):
        self.ws = SimpleWebSocket(ws_url, timeout=timeout)
        self._id = 0
        self.events = []

    def call(self, method, params=None, session_id=None):
        self._id += 1
        req_id = self._id
        msg = {'id': req_id, 'method': method, 'params': params or {}}
        if session_id:
            msg['sessionId'] = session_id
        self.ws.send_text(json.dumps(msg))
        while True:
            raw = self.ws.recv_text()
            data = json.loads(raw)
            if data.get('id') == req_id:
                if 'error' in data:
                    raise RuntimeError(f"CDP {method} failed: {data['error']}")
                return data.get('result', {})
            self.events.append(data)

    def evaluate(self, expression, await_promise=True, session_id=None):
        res = self.call(
            'Runtime.evaluate',
            {
                'expression': expression,
                'awaitPromise': await_promise,
                'returnByValue': True,
            },
            session_id=session_id,
        )
        if 'exceptionDetails' in res:
            exc = res['exceptionDetails']
            desc = exc.get('exception', {}).get('description') or exc.get('text') or str(exc)
            raise RuntimeError(f'JS evaluation exception: {desc}')
        return res.get('result', {}).get('value')

    def close(self):
        self.ws.close()


# ----------------------------- Files for the test pages -----------------------------

def send_file(handler, path, kind='application/octet-stream'):
    """Answers a request with a file, or with the part of it that the Range header asks for
    (the extension downloads its model in parts)."""
    size = os.path.getsize(path)
    m = re.match(r'bytes=(\d+)-(\d+)$', handler.headers.get('Range', ''))
    a, b = (int(m[1]), min(int(m[2]), size - 1)) if m else (0, size - 1)
    if a >= size:
        handler.send_error(416)
        return
    handler.send_response(206 if m else 200)
    if m:
        handler.send_header('Content-Range', f'bytes {a}-{b}/{size}')
    handler.send_header('Content-Type', kind)
    handler.send_header('Content-Length', str(b - a + 1))
    handler.end_headers()
    with open(path, 'rb') as f:
        f.seek(a)
        left = b + 1 - a
        while left:
            data = f.read(min(left, 1 << 20))
            handler.wfile.write(data)
            left -= len(data)


# ----------------------------- Chrome Launcher Helper -----------------------------

def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def chrome_command(root):
    if os.environ.get('CHROME'):
        return shlex.split(os.environ['CHROME'])
    for name in ('google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser'):
        if shutil.which(name):
            return [name]
    return ['flatpak', 'run', f'--filesystem={ROOT}:ro', f'--filesystem={root}:rw', 'com.google.Chrome']


class HeadlessChrome:
    def __init__(self, extra_args=None, gpu=False):
        self.port = free_port()
        # On disk, not in /tmp, which can be in memory: a profile can hold the whole model.
        root = os.path.expanduser('~/.cache/rubiyomi-live-subs/chrome')
        os.makedirs(root, exist_ok=True)
        self.udir = tempfile.mkdtemp(prefix='chrome_ext_test_', dir=root)
        self.log_path = os.path.join(self.udir, 'chrome.log')
        self.log_file = open(self.log_path, 'wb')
        cmd = [
            *chrome_command(root),
            '--headless=new',
            '--mute-audio',
            f'--user-data-dir={self.udir}',
            f'--remote-debugging-port={self.port}',
            '--no-first-run',
            '--no-default-browser-check',
            '--disable-background-networking',
            *(['--enable-features=Vulkan', '--use-gl=angle', '--use-angle=vulkan', '--ignore-gpu-blocklist']
              if gpu else ['--disable-gpu']),
            '--autoplay-policy=no-user-gesture-required',
        ]
        if extra_args:
            cmd.extend(extra_args)
        cmd.append('about:blank')
        self.proc = subprocess.Popen(cmd, stdout=self.log_file, stderr=self.log_file)
        self.version = self._wait_ready()

    def _wait_ready(self):
        deadline = time.time() + 60.0
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{self.port}/json/version', timeout=1) as r:
                    return json.loads(r.read().decode('utf-8'))
            except Exception:
                time.sleep(0.2)
        self.close()
        raise RuntimeError('Headless Chrome CDP did not become ready in time')

    def list_targets(self):
        with urllib.request.urlopen(f'http://127.0.0.1:{self.port}/json/list', timeout=3) as r:
            return json.loads(r.read().decode('utf-8'))

    def browser_cdp(self, timeout=25.0):
        return CDPClient(self.version['webSocketDebuggerUrl'], timeout=timeout)

    def close(self):
        try:
            cdp = self.browser_cdp()
            cdp.call('Browser.close')
            cdp.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=4)
        except Exception:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        # Belt-and-suspenders: kill any surviving inner Flatpak Chrome procs bound strictly to self.udir
        needle = f'--user-data-dir={self.udir}'
        my_pids = {os.getpid(), os.getppid()}
        for sig in (15, 9):
            found = []
            try:
                for entry in os.listdir('/proc'):
                    if not entry.isdigit():
                        continue
                    pid = int(entry)
                    if pid in my_pids:
                        continue
                    try:
                        with open(f'/proc/{pid}/cmdline', 'rb') as cf:
                            parts = [p.decode('utf-8', 'ignore') for p in cf.read().split(b'\x00') if p]
                    except Exception:
                        continue
                    if not parts:
                        continue
                    exe = parts[0]
                    if (exe.endswith('/chrome') or os.path.basename(exe) == 'chrome') and any(needle in p for p in parts):
                        found.append(pid)
            except Exception:
                pass
            if not found:
                break
            for pid in found:
                try:
                    os.kill(pid, sig)
                except Exception:
                    pass
            time.sleep(0.25)
        try:
            self.log_file.close()
        except Exception:
            pass
        shutil.rmtree(self.udir, ignore_errors=True)


def load_extension(browser, path, allow=()):
    """Loads the unpacked extension and returns its ID. `allow`: optional hosts that the user has
    allowed. A test cannot answer Chrome's question, so a version that required these hosts is
    installed first: an update keeps the access."""
    if allow:
        with open(os.path.join(path, 'manifest.json'), encoding='utf-8') as f:
            manifest = json.load(f)
        os.makedirs(os.path.join(ROOT, 'target'), exist_ok=True)
        with tempfile.TemporaryDirectory(dir=os.path.join(ROOT, 'target')) as before:
            with open(os.path.join(before, 'manifest.json'), 'w', encoding='utf-8') as f:
                json.dump({'manifest_version': 3, 'name': 'before', 'version': '0.0.1', 'key': manifest['key'], 'host_permissions': list(allow)}, f)
            browser.call('Extensions.loadUnpacked', {'path': before})
            return browser.call('Extensions.loadUnpacked', {'path': path})['id']
    return browser.call('Extensions.loadUnpacked', {'path': path})['id']

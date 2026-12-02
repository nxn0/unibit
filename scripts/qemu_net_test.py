#!/usr/bin/env python3
"""
End-to-end test of the unikernel network stack against local servers.

Starts, on the host (reachable from the guest as 10.0.2.2 via QEMU user net):
  * an HTTP/1.1 server: fixed-length, chunked, close-delimited, redirects, 404
  * openssl s_server TLS 1.3 endpoints (ChaCha20-Poly1305 and AES-128-GCM)
then boots the kernel, issues /get commands over COM1 and checks status codes,
sizes and SHA-256 of every body.  Run with --loss N to drop ~1/N frames in
the guest NIC path (exercises TCP retransmission / recovery).

  scripts/qemu_net_test.py [--loss 0] [--internet] [--usb ecm|rndis]
"""
import argparse
import hashlib
import http.server
import os
import random
import re
import shutil
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def make_handler(files):
    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def send_body(self, body, ctype="application/octet-stream"):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            data = self.rfile.read(n)
            self.send_body(b"posted:" + data, "text/plain")

        def do_GET(self):
            p = self.path
            if p == "/big.bin":
                self.send_body(files["big"])
            elif p == "/small.bin":
                self.send_body(files["small"])
            elif p == "/chunked":
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                b, i, rng = files["big"], 0, random.Random(7)
                while i < len(b):
                    k = rng.choice([1, 7, 100, 1460, 4096, 30000])
                    c = b[i:i + k]
                    self.wfile.write(b"%x;ext=1\r\n" % len(c) + c + b"\r\n")
                    i += k
                self.wfile.write(b"0\r\n\r\n")
            elif p == "/close":
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(files["mid"])
                self.close_connection = True
            elif p == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/small.bin")
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif p == "/rel/redirect":
                self.send_response(301)
                self.send_header("Location", "../small.bin")
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif p == "/loop":
                self.send_response(302)
                self.send_header("Location", "/loop")
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif p == "/page.html":
                self.send_body(b"<html><head><title>T</title><script>var x='<p>no';</script></head>"
                               b"<body><nav>menu</nav><main><h1>Unikernel &amp; Web</h1><p>Caf&eacute; "
                               b"&#8220;quoted&#8221; &lt;tag&gt;</p><ul><li>one</li><li>two</li></ul>"
                               b"</main></body></html>", "text/html; charset=utf-8")
            else:
                self.send_response(404)
                self.send_header("Content-Length", "9")
                self.end_headers()
                self.wfile.write(b"not found")
    return H


class TServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", type=int, default=0, help="guest drops ~1/N frames")
    ap.add_argument("--internet", action="store_true", help="also fetch real HTTPS sites")
    ap.add_argument("--kernel", default=os.path.join(ROOT, "build/unibit32.elf"))
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--usb", choices=["ecm", "rndis"],
                    help="no PCI NIC: network over QEMU's usb-net on an xHCI controller")
    a = ap.parse_args()

    tmp = tempfile.mkdtemp(prefix="unibit-net-")
    rng = random.Random(1234)
    files = {"big": rng.randbytes(1_000_000), "small": rng.randbytes(3000),
             "mid": rng.randbytes(200_000)}
    for k, v in files.items():
        open(os.path.join(tmp, k + ".bin"), "wb").write(v)
    sha = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}

    hport = free_port()
    srv = TServer(("127.0.0.1", hport), make_handler(files))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    # TLS 1.3 servers (self-signed EC cert: the client does not verify chains)
    key, crt = os.path.join(tmp, "k.pem"), os.path.join(tmp, "c.pem")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256",
                    "-keyout", key, "-out", crt, "-days", "1", "-nodes", "-subj", "/CN=10.0.2.2"],
                   check=True, capture_output=True)
    tls = {}
    procs = []
    for suite in ["TLS_CHACHA20_POLY1305_SHA256", "TLS_AES_128_GCM_SHA256"]:
        port = free_port()
        procs.append(subprocess.Popen(
            ["openssl", "s_server", "-accept", f"127.0.0.1:{port}", "-key", key, "-cert", crt,
             "-tls1_3", "-ciphersuites", suite, "-WWW", "-quiet", "-naccept", "1000"],
            cwd=tmp, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        tls[suite] = port
    time.sleep(0.5)

    H = f"http://10.0.2.2:{hport}"
    cases = [  # (command, expected status or error substring, expected sha key or None)
        (f"/get {H}/small.bin", 200, "small"),
        (f"/get {H}/big.bin", 200, "big"),
        (f"/get {H}/chunked", 200, "big"),
        (f"/get {H}/close", 200, "mid"),
        (f"/get {H}/redirect", 200, "small"),
        (f"/get {H}/rel/redirect", 200, "small"),
        (f"/get {H}/missing", 404, None),
        (f"/get {H}/loop", "too many redirects", None),
        (f"/get https://10.0.2.2:{tls['TLS_CHACHA20_POLY1305_SHA256']}/big.bin", 200, "big"),
        (f"/get https://10.0.2.2:{tls['TLS_AES_128_GCM_SHA256']}/big.bin", 200, "big"),
        (f"/get https://10.0.2.2:{tls['TLS_CHACHA20_POLY1305_SHA256']}/small.bin", 200, "small"),
        (f"/get https://10.0.2.2:{hport}/small.bin", "TLS", None),     # TLS to a plain port
        (f"/get http://10.0.2.2:{free_port()}/", "connect", None),      # nothing listening
        ("/get https://no-such-host.invalid/", "DNS", None),
        (f"/get {H}/big.bin", 200, "big"),     # connection reuse after errors
    ]
    if a.internet:
        cases += [("/get https://example.com/", 200, None),
                  ("/get https://en.wikipedia.org/wiki/Special:Random", 200, None)]
    cmds = [c for c, _, _ in cases] + [f"/fetch {H}/page.html", "/net"]

    append = f"netloss={a.loss}" if a.loss else ""
    extra = []
    if a.usb:
        append += f" usbnet={a.usb}"
        extra = ["--nic", "none"] + [f"--qemu-arg={x}" for x in
                 ["-device", "qemu-xhci,id=xhci", "-netdev", "user,id=u0",
                  "-device", "usb-net,netdev=u0,bus=xhci.0"]]
    cmd = [sys.executable, os.path.join(HERE, "qemu_chat_test.py"), "--kernel", a.kernel, "--smp", "2",
           "--timeout", str(a.timeout), "--append", append.strip(), *extra, "--", *cmds]
    t0 = time.time()
    out = subprocess.run(cmd, capture_output=True, text=True, errors="replace").stdout
    dt = time.time() - t0
    for p in procs:
        p.kill()
    srv.shutdown()
    shutil.rmtree(tmp, ignore_errors=True)

    # split the transcript per command (each command is echoed after the prompt)
    fails = 0
    pos = 0
    for c, want, key in cases:
        i = out.find("> " + c, pos)
        if i < 0:
            print(f"FAIL  {c}: command never ran")
            fails += 1
            continue
        j = out.find("\n> ", i + 2)
        seg = out[i:j if j > 0 else len(out)]
        pos = i + 2
        m = re.search(r"GET status=(\d+) bytes=(\d+)(.*?) ms=(\d+).*?tls=(\S+)\s+sha256=([0-9a-f]{64})", seg, re.S)
        if isinstance(want, int):
            ok = m and int(m.group(1)) == want and "truncated" not in m.group(3)
            if ok and key:
                ok = m.group(6) == sha[key] and int(m.group(2)) == len(files[key])
            info = (f"status {m.group(1)} {m.group(2)} B {m.group(4)} ms {m.group(5)}" if m
                    else seg.strip().splitlines()[-1][:100])
        else:
            ok = (not m) and want.lower() in seg.lower()
            info = seg.strip().splitlines()[-1].strip()[:100]
        print(f"{'ok  ' if ok else 'FAIL'}  {c[:72]:72s} {info}")
        fails += not ok
    page = out[out.find("/fetch "):]
    want_text = ["Unikernel & Web", "Café \"quoted\" <tag>", "- one", "- two"]
    bad = [w for w in want_text if w not in page] + [w for w in ["menu", "no'"] if w in page.split("/net")[0]]
    print(f"{'ok  ' if not bad else 'FAIL'}  html_to_text {'' if not bad else bad}")
    fails += bool(bad)
    if "halting." not in out:
        print("FAIL  VM did not reach /halt cleanly")
        fails += 1
    print(f"\n{len(cases) + 1 - fails}/{len(cases) + 1} passed (loss 1/{a.loss or 'inf'}) in {dt:.1f} s")
    if fails:
        open("/tmp/unibit_net_test.log" if not os.environ.get("NETLOG") else os.environ["NETLOG"],
             "w").write(out)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
GUI-path test: boot with a VGA display, type a prompt through the PS/2
keyboard (QEMU monitor `sendkey`, i.e. real scancodes into the i8042), then
screendump the VGA text screen to a PNG.

  scripts/qemu_vga_test.py [--text "Once upon a time"] [--out build/vga.png]
                           [--iso build/unibit.iso] [--cpu IvyBridge]
"""
import argparse
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import zlib

KEYS = {" ": "spc", "\n": "ret", ".": "dot", ",": "comma", "/": "slash", "-": "minus",
        "'": "apostrophe", "!": "shift-1", "?": "shift-slash"}


def keyname(c):
    if c in KEYS:
        return KEYS[c]
    if c.isupper():
        return "shift-" + c.lower()
    return c


def ppm_to_png(ppm, png):
    data = open(ppm, "rb").read()
    parts = data.split(b"\n", 3)
    w, h = map(int, parts[1].split())
    px = parts[3]
    raw = b"".join(b"\0" + px[y * w * 3:(y + 1) * w * 3] for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    out += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    open(png, "wb").write(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="Once upon a time")
    ap.add_argument("--out", default="build/vga.png")
    ap.add_argument("--iso")
    ap.add_argument("--cpu", default="max")
    ap.add_argument("--append", default="seed=3 max=60")
    ap.add_argument("--wait", type=float, default=25)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp()
    mon = os.path.join(tmp, "mon.sock")
    serial = os.path.join(tmp, "serial.log")
    accel = ["-accel", "kvm", "-cpu", "host"] if os.access("/dev/kvm", os.W_OK) else \
        ["-accel", "tcg", "-cpu", a.cpu]
    cmd = ["qemu-system-x86_64", "-machine", "pc", *accel, "-m", "1G", "-no-reboot",
           "-display", "none", "-vga", "std", "-monitor", f"unix:{mon},server,nowait",
           "-serial", f"file:{serial}", "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04"]
    cmd += ["-cdrom", a.iso] if a.iso else ["-kernel", "build/unibit32.elf", "-append", a.append]
    q = subprocess.Popen(cmd)
    for _ in range(100):
        if os.path.exists(mon):
            break
        time.sleep(0.1)
    s = socket.socket(socket.AF_UNIX)
    s.connect(mon)
    s.settimeout(1)

    def monitor(c):
        s.sendall((c + "\n").encode())
        time.sleep(0.05)
        try:
            s.recv(65536)
        except socket.timeout:
            pass

    deadline = time.time() + 120
    while time.time() < deadline:
        if os.path.exists(serial) and b"\n\x1b[0;95m> " in open(serial, "rb").read():
            break
        time.sleep(0.3)
    else:
        print("[vga] FAIL: never reached prompt")
        q.kill()
        return 1
    for c in a.text + "\n":
        monitor("sendkey " + keyname(c))
    time.sleep(a.wait)
    ppm = os.path.join(tmp, "screen.ppm")
    monitor(f"screendump {ppm}")
    time.sleep(1)
    ppm_to_png(ppm, a.out)
    log = open(serial, "rb").read().decode("utf-8", "replace")
    monitor("quit")
    q.wait(timeout=10)
    typed = a.text in log
    print(f"[vga] screenshot -> {a.out}; PS/2 input echoed on serial: {typed}")
    return 0 if typed else 1


if __name__ == "__main__":
    sys.exit(main())

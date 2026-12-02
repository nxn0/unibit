#!/usr/bin/env python3
"""
Boot the unikernel headless in QEMU and drive a real conversation over COM1,
exactly as a user would type it.  Exits non-zero if the VM crashes, never
shows a prompt, or a turn produces no output.

  scripts/qemu_chat_test.py [--kernel build/unibit32.elf] [--iso X.iso]
                            [--initrd model.gguf] [--mem 1G] [--cpu max]
                            [--append "..."] [--timeout 600] -- "prompt 1" "/stats" ...
"""
import argparse
import os
import re
import select
import subprocess
import sys
import time

ANSI = re.compile(rb"\x1b\[[0-9;?]*[A-Za-z]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", default="build/unibit32.elf")
    ap.add_argument("--iso")
    ap.add_argument("--initrd")
    ap.add_argument("--mem", default="1G")
    ap.add_argument("--cpu", default="max")
    ap.add_argument("--smp", default=str(os.cpu_count() or 1))
    ap.add_argument("--append", default="")
    ap.add_argument("--nic", default="user,model=e1000", help="QEMU -nic value ('none' to disable)")
    ap.add_argument("--qemu-arg", action="append", default=[],
                    help="extra QEMU argument (repeatable), e.g. --qemu-arg=-device --qemu-arg=qemu-xhci")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--raw", action="store_true", help="keep ANSI escapes")
    ap.add_argument("--tcg", action="store_true", help="force TCG emulation even if KVM is usable")
    ap.add_argument("prompts", nargs="*")
    a = ap.parse_args()

    accel = ["-accel", "kvm", "-cpu", "host"] if os.access("/dev/kvm", os.W_OK) and not a.tcg else \
        ["-accel", "tcg,thread=multi,tb-size=512", "-cpu", a.cpu]
    cmd = ["qemu-system-x86_64", "-machine", "pc", *accel, "-smp", a.smp, "-m", a.mem, "-no-reboot",
           "-display", "none", "-serial", "stdio", "-monitor", "none",
           "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04", "-nic", a.nic] + a.qemu_arg
    if a.iso:
        cmd += ["-cdrom", a.iso]
    else:
        cmd += ["-kernel", a.kernel, "-append", a.append]
        if a.initrd:
            cmd += ["-initrd", a.initrd]
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    buf = b""
    t_start = time.time()
    shown = [0]

    def flush_text(b, upto):
        # print only complete lines/escapes so UTF-8 and ANSI never split
        cut = b.rfind(b"\n") + 1
        if a.raw or cut <= upto:
            if a.raw:
                sys.stdout.buffer.write(b[upto:])
                sys.stdout.flush()
                return len(b)
            return upto
        txt = ANSI.sub(b"", b[upto:cut]).replace(b"\r", b"")
        sys.stdout.write(txt.decode("utf-8", "replace"))
        sys.stdout.flush()
        return cut

    def pump(until, timeout):
        nonlocal buf
        end = time.time() + timeout
        while time.time() < end:
            r, _, _ = select.select([p.stdout], [], [], 0.2)
            if r:
                chunk = os.read(p.stdout.fileno(), 65536)
                if not chunk:
                    return False
                buf += chunk
                shown[0] = flush_text(buf, shown[0])
                if until(buf):
                    return True
            elif p.poll() is not None:
                return False
        return False

    def at_prompt(b):
        return ANSI.sub(b"", b).endswith(b"\n> ")

    ok = pump(at_prompt, a.timeout)
    if not ok:
        print("\n[test] FAIL: no prompt (crash or timeout)")
        p.kill()
        return 1
    for pr in a.prompts + ["/halt"]:
        sys.stdout.write("> " + pr + "\n")
        buf = b""
        shown[0] = 0
        time.sleep(0.2)
        for ch in pr.encode():          # type it, one key at a time
            p.stdin.write(bytes([ch]))
            p.stdin.flush()
            time.sleep(0.002)
        p.stdin.write(b"\r")
        p.stdin.flush()
        if pr == "/halt":
            pump(lambda b: False, 20)
            break
        if not pump(at_prompt, a.timeout):
            print(f"\n[test] FAIL: no prompt after {pr!r}")
            p.kill()
            return 1
        text = ANSI.sub(b"", buf).decode("utf-8", "replace")
        if not pr.startswith("/") and "tok/s" not in text:
            print(f"\n[test] FAIL: no telemetry after {pr!r}")
            p.kill()
            return 1
    rc = p.wait(timeout=30)
    print(f"\n[test] qemu exit code {rc} ({time.time() - t_start:.1f}s)")
    # isa-debug-exit: exit(0) -> status 1
    return 0 if rc == 1 else 1


if __name__ == "__main__":
    sys.exit(main())

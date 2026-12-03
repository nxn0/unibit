# UniBit — BitNet b1.58 on a freestanding x86_64 unikernel

UniBit boots straight into a terminal chat with a **BitNet b1.58 ternary LLM**.
There's no OS, no libc and no libm underneath. The kernel is a Multiboot1/2
image written in C11 and x86_64 assembly. It runs the full BitNet forward pass
(`bitnet.cpp` rewritten as dependency-free C) with hand-written
AVX2 / SSSE3 / SSE2 integer kernels for the ternary I2_S matmuls, on every core.

It also has its own network stack (Ethernet drivers for Intel, Atheros and
Realtek NICs, **USB tethering from a phone** over its own xHCI host
controller driver, ARP/IPv4/UDP/DHCP/DNS/TCP, a from-scratch TLS 1.3 client
and HTTP/1.1), so the 2B chat model can **search the web** and read pages to
answer questions. It boots on real PCs from a USB stick, BIOS or UEFI.

```
> Who is the CEO of OpenAI?
⏺ Searching the web: OpenAI CEO
  ⎿ 4 results from wikipedia in 1.4 s
    [1] Sam Altman · en.wikipedia.org
    [2] OpenAI · en.wikipedia.org
⏺ Sam Altman is the CEO of OpenAI.
```

```
╭────────────────────────────────────────────────────────────────╮
│ ✻ Welcome to UniBit                                            │
│   BitNet b1.58 ternary LLM on a freestanding x86_64 unikernel  │
│   no OS · no libc · I2_S {-1,0,+1} weights · int8 SIMD         │
╰────────────────────────────────────────────────────────────────╯
> Once upon a time
⏺ Once upon a time, there was a little girl named Lily ...
  ⎿ 87 tok · 34.2 tok/s · prefill 5 tok 0.08 s · ctx 92/512
```

## Quick start

```sh
make                 # kernel with the embedded tiny TinyStories BitNet model
make run             # QEMU window (VGA + PS/2) mirrored to this terminal (COM1; Ctrl-A X quits)
make run-nographic   # serial only (Ctrl-A X quits QEMU)
make iso run-iso     # GRUB Multiboot2 ISO (USB-stick / real hardware bootable)

make fetch-2b        # microsoft/bitnet-b1.58-2B-4T-gguf, ~1.2 GB
make run-2b          # 2B model passed as a multiboot module (-initrd), 4 GiB RAM
make iso-2b          # ISO with the 2B GGUF packed as a GRUB module2
```

The run targets use `-accel kvm -cpu host` when `/dev/kvm` is usable and fall
back to `-accel tcg,thread=multi -cpu max` otherwise. They attach an e1000 NIC
on QEMU user networking (`NIC="-nic user,model=e1000"`; `NIC="-nic none"`
boots without one). `-smp` defaults to
`nproc`. To try the exact feature set of an Ivy Bridge laptop, use
`make run CPU=IvyBridge` (SSSE3 + AVX1, no AVX2/FMA).

> **KVM:** if `/dev/kvm` is missing, check `grep -c vmx /proc/cpuinfo`. If it
> prints 0, VT-x is off in firmware: enable "Intel Virtualization Technology"
> in the BIOS, then `sudo modprobe kvm_intel`. On laptops without a CMOS cell,
> a fully drained battery resets the BIOS to defaults and turns VT-x off again.
> On the i5-3210M (2C/4T, KVM) the tiny model runs at ~1800–2000 tok/s and the
> 2B model at ~10–12 tok/s.

### Booting real hardware

`make iso-2b` builds `build/unibit-2b.iso` (GRUB + kernel + the 2B model,
~1.2 GB). It is a hybrid image, so write it to a USB stick and boot from it:

```sh
make iso-2b
sudo dd if=build/unibit-2b.iso of=/dev/sdX bs=4M conv=fsync status=progress   # sdX = the stick!
```

* **Firmware**: BIOS or UEFI both work. On UEFI, turn **Secure Boot off** (the
  GRUB image is unsigned). Under UEFI there's no VGA text mode, so the kernel
  draws its own text on the GOP framebuffer (8x16 font, write-combined).
* **RAM**: the 2B model needs about 2 GB (1.2 GB of weights plus the KV cache).
* **Keyboard**: a laptop's built-in (PS/2) keyboard and USB keyboards both work.
  The kernel takes the USB controller from the firmware, so it has its own HID
  driver.
* **Network**, whichever works first (`/net` shows them all, `*` = in use):
  * **Ethernet cable**: Intel e1000/e1000e (8254x, 82571-82574, 82583),
    Qualcomm Atheros AR8161/AR8162/AR8171/AR8172 and Killer E2200/E2400/E2500
    (`alx`), Realtek RTL8111/8168/8101/8169 (`r8169`). DHCP runs at boot.
  * **USB tethering from a phone**: plug the phone into a USB port and turn on
    *USB tethering* (Android: Settings > Network > Hotspot & tethering). RNDIS,
    CDC-NCM and CDC-ECM are supported. iPhones use Apple's own protocol and
    are not supported yet.
  * Wi-Fi is not supported: every Wi-Fi chip needs vendor firmware plus an
    802.11/WPA2 stack.
  * A cable or phone added after boot is picked up on the next web request, or
    with `/dhcp`. If the link drops, the stack switches to another interface
    that has one.
* If the machine's NIC isn't supported, `/net` lists the PCI network
  controllers it found (vendor:device). `usb=0` on the kernel command line
  leaves the USB controller to the firmware. `usbdebug=1` traces USB
  enumeration.
* Intel 7/8/9-series chipsets: the kernel routes the USB 2 ports from EHCI to
  xHCI itself. If the BIOS has a "USB 3.0 mode" option, use Auto or Enabled.

### Terminal commands

| command | effect |
|---|---|
| `/clear` | reset the conversation: rewinds the bump allocator to the pre-KV-cache mark and re-creates the KV cache |
| `/stats` | model shape, tokens, ms per forward, memory, sampler |
| `/bench` | one forward pass at each SIMD level (scalar / SSE2 / SSSE3(+AVX) / AVX2) |
| `/temp f` `/topk n` `/topp f` `/rep f` `/max n` | sampler settings |
| `/simd scalar\|sse2\|ssse3\|avx2` | switch kernel tier at runtime |
| `/web on\|off` | let the chat model call the web search tool (on by default when the network is up) |
| `/search q` | web search: DuckDuckGo HTML results, Wikipedia search API as fallback |
| `/fetch url` | download an http/https page and show it as plain text |
| `/get url` | raw GET: status, size, SHA-256, TLS suite, time |
| `/net` `/ping host` | network configuration and counters, ICMP echo |
| `/dhcp` | redo link detection + DHCP (cable plugged in or phone tethering turned on after boot) |
| `/usb` | xHCI controller and the devices on its ports |
| `/halt` `/reboot` | power off (QEMU exits) or reset |

Ctrl-C (serial or PS/2) interrupts generation. Backspace and Ctrl-U edit the line.
Kernel command line (`APPEND="..."` or the GRUB entry): `ctx=2048 temp=0.7
topk=40 topp=0.9 rep=1.1 max=256 seed=1 simd=ssse3 smp=4 tcg=0|1`, and for
the network `net=0`, `web=0`, `ip=10.0.2.15/24 gw=10.0.2.2 dns=10.0.2.3`
(static instead of DHCP) and `netloss=N` (drop ~1/N frames, for testing).

## Web tool

With the 2B chat model and a network, the agent loads a short system prompt
(once; `/clear` keeps it in the KV cache) that tells the model it may answer
with a single line `SEARCH: <query>`. The agent holds back output while it
could still be that tag, runs the search, feeds the top three results back as a
`Tool:` turn and lets the model answer from them (at most two searches per
question). A URL in your message is fetched and its text handed to the model
the same way, so `summarize https://example.com` works.

* search: DuckDuckGo's HTML endpoint, falling back to Wikipedia's search API
  (with plain-text intro extracts) when DuckDuckGo refuses or rate-limits;
  weather questions go to wttr.in
* fetch: Wikipedia articles through the extracts API; other pages reduced to
  text (scripts, styles, navigation dropped; `<main>`/`<article>` preferred)
* each tool round costs a prefill of roughly 250 tokens, about 20 s for the 2B
  model at ~11 tok/s; Ctrl-C interrupts searches and prefills cleanly

**Security:** TLS 1.3 gives encryption and integrity, but the kernel has no CA
store and does **not** validate certificates, so an active man-in-the-middle
could impersonate a site. Don't send anything secret through it.

## Network stack

| layer | implementation |
|---|---|
| NIC | `drivers/nic.c` keeps every interface it finds and uses the first one with a link. Drivers, all polled: `e1000.c` Intel 8254x/8257x/82583 (QEMU `e1000`, `e1000e`); `alx.c` Atheros AR816x/AR817x, Killer E2x00 (the Linux `alx` bring-up: PCIe/PHY/MAC reset, MDIO, TPD/RFD/RRD rings); `rtl8169.c` Realtek RTL8111/8168/8101/8169 (C+ descriptor rings); `usbnet.c` USB tethering |
| USB | `drivers/xhci.c`: xHCI host controller with no interrupts: firmware hand-off, EHCI->xHCI port routing on Intel PCHs, command/event/transfer rings, Address Device, control/bulk/interrupt transfers, stall recovery, hot-plug (a phone re-enumerates when tethering is switched on). `usbnet.c`: RNDIS, CDC-NCM (NTB16) and CDC-ECM. `usbkbd.c`: HID boot keyboard |
| L2/L3 | Ethernet II, ARP with a 16-entry cache, IPv4 (DF set, no fragment reassembly), ICMP echo |
| UDP | DHCP client (DISCOVER/OFFER/REQUEST/ACK), DNS A-record resolver with a TTL cache |
| TCP | client only: MSS option, 64 KiB receive window with out-of-order reassembly, go-back-N retransmission with exponential backoff, FIN/RST, RST for stray segments |
| TLS | `net/tls.c`: TLS 1.3, X25519, ChaCha20-Poly1305 or AES-128-GCM, SNI + ALPN, KeyUpdate; `net/crypto.c` has SHA-256/HMAC/HKDF, X25519, ChaCha20-Poly1305, AES-128-GCM, checked against RFC vectors at boot |
| HTTP | `net/http.c`: HTTP/1.1 GET/POST, Content-Length / chunked / close-delimited bodies, redirects with dot-segment resolution |

Key material comes from RDRAND (when present) and TSC jitter, mixed with SHA-256.
Everything runs polled on the boot CPU; there are no interrupts. TLS, HTTP and
the web tool are written against `net/netapi.h`, which `scripts/host/net_host.c`
also implements with Linux sockets, so `make web-host` builds the same code as a
Linux tool (`build/web_host search "..."`, `fetch URL`, `get URL`, `selftest`).
`make net-test` boots the kernel against local HTTP and TLS 1.3 servers and
checks status codes and the SHA-256 of every body; `make net-test LOSS=20`
repeats it while the guest drops about 1 in 20 frames each way.

## Models

Both models use the same GGUF loader and the same `bitnet-b1.58` graph.

| | embedded tiny model | BitNet-b1.58-2B-4T |
|---|---|---|
| source | trained here: `scripts/train_tiny.py` (numpy, STE) on TinyStories | `microsoft/bitnet-b1.58-2B-4T-gguf` |
| shape | dim 256, 4 layers, 4/2 GQA heads, ffn 640, vocab 2048 | dim 2560, 30 layers, 20/5 heads, ffn 6912, vocab 128256 |
| weights | 2.75 M ternary (I2_S) + F16 tied embedding | 2.08 B ternary (I2_S) + F16 tied embedding |
| delivery | `.incbin` into the kernel (`.model` section) | multiboot module (`-initrd` / GRUB `module2`) |
| mode | story completion | chat (`User: …<\|eot_id\|>Assistant: `) |

If a GGUF multiboot module is present it takes priority over the embedded blob.

**Rebuilding the tiny model** (all CPU, numpy only):

```sh
python3 -m venv .venv && .venv/bin/pip install numpy   # wheel ships OpenBLAS
.venv/bin/python scripts/bpe.py train  models/dl/TinyStoriesV2-GPT4-valid.txt models/tiny/tok.json 2048
.venv/bin/python scripts/bpe.py encode models/dl/TinyStoriesV2-GPT4-valid.txt models/tiny/tok.json models/tiny/ids.npy
.venv/bin/python scripts/train_tiny.py --steps 2500      # --resume continues
make model && make                                       # export GGUF, re-embed
```

`scripts/train_tiny.py --gradcheck` checks the hand-written backward pass
against finite differences.

**Fine-tuning on web text** (stories, survival skills, science, maths, code):

```sh
.venv/bin/pip install pyarrow   # reads the Simple Wikipedia parquet dump
make ft-data        # scripts/fetch_corpus.py + scripts/prepare_ft.py
make ft-train       # starts from models/tiny/ckpt.npz, writes models/tiny_ft/ (re-run resumes)
make ft-model       # models/tiny_ft/tiny_ft.gguf
make EMBED=models/tiny_ft/tiny_ft.gguf run
```

`fetch_corpus.py` builds `models/dl/ft/corpus.txt` from openly licensed
sources:
* Simple English Wikipedia: topic-searched in the
  `wikimedia/wikipedia` plain-text dump, since the API rate-limits bulk reads.
* Hand-picked English Wikipedia and Wikivoyage survival pages: fire making,
  water, shelter, first aid, navigation and so on.
* Wikibooks: Outdoor Survival, First Aid and the Python books.
* Rosetta Code: task descriptions with Python 3 solutions.
* Project Gutenberg: Aesop, Grimm, Andersen, Robinson Crusoe, Swiss Family
  Robinson, Call of the Wild and other public-domain stories.

Text is normalised to ASCII. The Wikimedia and Rosetta text is CC BY-SA /
GFDL. Every response is cached in `models/dl/ft/cache`, so re-runs work
offline. `prepare_ft.py` mixes in 30% TinyStories so the model keeps its story
skills, then tokenizes with the existing 2048-token BPE. The tokenizer and
architecture don't change, so the fine-tuned GGUF drops straight into the
kernel. A ~3M-parameter model picks up the style and vocabulary of this text
much more than its facts.

## Architecture

```
boot/boot.S            Multiboot1+2 headers; 32-bit entry -> zero .bss -> CPUID
                       long-mode check -> identity map (64 GiB of 1 GiB pages, or
                       16 GiB of 2 MiB pages) -> PAE/LME/PG -> 64-bit GDT ->
                       CR0/CR4/XCR0 (x87+SSE+AVX state) -> MXCSR FTZ|DAZ -> kmain
boot/grub*.cfg         GRUB Multiboot2 entries (tiny / 2B module)
linker.ld              1 MiB load address, page-aligned .model blob section
arch/x86_64/
  simd.S               hand-written kernels (see below)
  trampoline.S         AP real-mode -> long-mode trampoline (copied to 0x8000)
  smp.c                LAPIC INIT-SIPI-SIPI, hlt + IPI idle, parallel_for
  cpu.c idt.c isr.S    CPUID, TSC calibration (PIT ch2), PIC mask, IDT with
                       crash reports instead of triple faults
  paging.c             device memory types (UC for registers, WC for the
                       framebuffer via PAT), maps 64-bit BARs above the boot map
kernel/
  kmain.c              bring-up sequence
  multiboot.c          MB1/MB2 memory map, modules, command line
  mem.c                memory ranges + deterministic bump allocator (mark/release)
  console.c            VGA + COM1 mirrored output, merged serial/PS2 line input
  agent.c              User -> Agent loop, chat template, streaming, telemetry
  lib.c kfmt.c         memcpy/memset/..., printf, expf/exp/log/pow/sincos, RNG
  model_blob.S         .incbin of the embedded GGUF
drivers/               vga.c (VGA text at 0xB8000 or a UEFI/VBE framebuffer with
                       font8x16.c; status bar, cursor, UTF-8->CP437),
                       serial.c (16550 @ 0x3F8), keyboard.c (i8042, set 1),
                       pci.c (config space, capabilities, power), nic.c,
                       e1000.c alx.c rtl8169.c (Ethernet), xhci.c (USB host),
                       usbnet.c (RNDIS/NCM/ECM tethering), usbkbd.c (HID)
net/
  stack.c              ARP, IPv4, ICMP, UDP, DHCP, DNS, TCP + netapi.h glue
  crypto.c tls.c       SHA-256/HKDF, X25519, ChaCha20-Poly1305, AES-GCM; TLS 1.3
  http.c web.c         HTTP/1.1 client; search, fetch, HTML/JSON -> text
nn/
  bitnet.c             forward pass, KV cache, int8 LM head, sampler
  tokenizer.c          byte-level BPE (GPT-2/LLaMA-3), LLaMA-3 pre-tokenizer
  gguf.c               zero-copy GGUF v2/v3 reader
  ops.c                SIMD dispatch, scalar reference kernels, boot self-test
scripts/               bpe.py, train_tiny.py, export_gguf.py, gguf_inspect.py,
                       fetch_corpus.py, prepare_ft.py (fine-tune data),
                       fetch_2b.sh, qemu_chat_test.py, qemu_vga_test.py,
                       qemu_net_test.py, host/host_main.c (same engine as a
                       Linux binary), host/web_host.c (same net code)
```

### The ternary matmul (I2_S)

The weights use BitNet's exact on-disk format: 2-bit codes `{0,1,2}` for
`{-1,0,+1}`, four per byte. Inside each 128-weight block, byte `j` holds weights
`j, j+32, j+64, j+96`. A single fp32 absmean scale per tensor follows the packed
data. Activations are quantized per token to int8 (`absmax → ±127`). Each output
row is then computed with integer instructions only:

```
vpsrlw/vpand        unpack 4 x 32 codes from one 32-byte load
vpmaddubsw          u8 code x s8 activation -> s16 pairs   (no multiplies by -1)
vpaddw, vpmaddwd    widen to s32, horizontal reduction once per row
y = (sum(code*a) - sum(a)) * (amax/127) * w_scale
```

There are three variants: `i2s_dot_avx2` (256-bit), `i2s_dot_ssse3` (Ivy Bridge
native: `pmaddubsw` on xmm) and `i2s_dot_sse2` (zero/sign-extend + `pmaddwd`).
The LM head is the F16 tied embedding, re-quantized at load to per-row int8 and
run with `vpsignb/vpabsb/vpmaddubsw`.

Under QEMU TCG (detected from the `TCGTCGTCGTCG` hypervisor CPUID signature,
override with `tcg=0|1` / host `--tcg 0|1`) `pmaddubsw`, `pmaddwd` and `psignb`
are out-of-line emulator helpers (~40-80 ns each) while shifts, logic, `paddw`
and `pmullw` are inline. The `*_tcg` kernel variants therefore widen to int16
with `psllw/psraw`, multiply with `pmullw` and process four weight rows per
call so the activation loads are shared. They give the same integers, so the
output is bit-identical; tiers show up as `AVX2/tcg`, `SSE2/tcg`, etc. The float kernels (RMSNorm sum of squares
and scale, RoPE, ReLU²·up, vector `exp` for softmax, absmax, int8 quantization)
come in AVX and SSE2 versions. AVX1 kernels are used on Sandy/Ivy Bridge, which
lack AVX2. At boot, every tier is checked against the scalar C reference.

## Verification

```sh
make check                                     # host harness: crypto + SIMD self-tests, generation
make net-test                                  # network stack vs local HTTP / TLS 1.3 servers
make net-test LOSS=20                          # same, dropping ~5% of frames
python3 scripts/qemu_net_test.py --usb rndis   # same over USB tethering (QEMU usb-net on xHCI)
python3 scripts/qemu_net_test.py --usb ecm
python3 scripts/qemu_chat_test.py -- "Once upon a time" "/stats" "/clear" "Tom had a ball"
python3 scripts/qemu_chat_test.py --cpu IvyBridge -- "The cat sat"     # SSSE3+AVX path
python3 scripts/qemu_chat_test.py --cpu qemu64 -- "The cat sat"        # SSE2 path, 2 MiB pages
python3 scripts/qemu_chat_test.py --iso build/unibit.iso -- "Hello"    # GRUB Multiboot2
python3 scripts/qemu_vga_test.py --cpu IvyBridge                       # PS/2 typing + VGA screenshot
```

`qemu_chat_test.py` types each prompt into COM1 one key at a time. It fails if
the VM crashes, a prompt never comes back, or a turn produces no telemetry.
`qemu_vga_test.py` types through the PS/2 controller (QEMU `sendkey`) and saves
a screenshot of the VGA screen.

## Unikraft build (`unikraft_app/`)

The same `nn/` engine, `simd.S` kernels and trained TinyStories GGUF, packaged
as a Unikraft 0.21 application (KVM platform, nolibc, multiboot). Unikraft
provides boot, paging, FPU/AVX state, the COM1 + VGA consoles and the
allocator. `unikraft_app/main.c` implements `nn/kplat.h` on top of it: a
malloc'd arena with mark/rewind for `/clear`, `ukplat_monotonic_clock` for
timing, and a single core. Serial input comes from `uk_console_in`, and PS/2
typing uses the same polled `drivers/keyboard.c`.

```sh
cd unikraft_app
make                # first run configures from defconfig, then builds build/unibit_qemu-x86_64
make run            # QEMU window + serial on this terminal
make run-nographic
```

It expects the Unikraft tree at `../../unikraft` (`UK_ROOT=...` to override).
Its UI is plain ASCII, because Unikraft's VGA console has no ANSI/UTF-8 support.
Commands: `/clear /stats /temp f /seed n /halt`.

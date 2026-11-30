# UniBit — BitNet b1.58 on a freestanding x86_64 unikernel

UniBit boots straight into a terminal chat with a **BitNet b1.58 ternary LLM**.
There's no OS, no libc and no libm underneath. The kernel is a Multiboot1/2
image written in C11 and x86_64 assembly. It runs the full BitNet forward pass
(`bitnet.cpp` rewritten as dependency-free C) with hand-written
AVX2 / SSSE3 / SSE2 integer kernels for the ternary I2_S matmuls, on every core.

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
back to `-accel tcg,thread=multi -cpu max` otherwise. `-smp` defaults to
`nproc`. To try the exact feature set of an Ivy Bridge laptop, use
`make run CPU=IvyBridge` (SSSE3 + AVX1, no AVX2/FMA).

> **KVM:** if `/dev/kvm` is missing, check `grep -c vmx /proc/cpuinfo`. If it
> prints 0, VT-x is off in firmware: enable "Intel Virtualization Technology"
> in the BIOS, then `sudo modprobe kvm_intel`. On laptops without a CMOS cell,
> a fully drained battery resets the BIOS to defaults and turns VT-x off again.
> On the i5-3210M (2C/4T, KVM) the tiny model runs at ~1800–2000 tok/s and the
> 2B model at ~10–12 tok/s.

### Terminal commands

| command | effect |
|---|---|
| `/clear` | reset the conversation: rewinds the bump allocator to the pre-KV-cache mark and re-creates the KV cache |
| `/stats` | model shape, tokens, ms per forward, memory, sampler |
| `/bench` | one forward pass at each SIMD level (scalar / SSE2 / SSSE3(+AVX) / AVX2) |
| `/temp f` `/topk n` `/topp f` `/rep f` `/max n` | sampler settings |
| `/simd scalar\|sse2\|ssse3\|avx2` | switch kernel tier at runtime |
| `/halt` `/reboot` | power off (QEMU exits) or reset |

Ctrl-C (serial or PS/2) interrupts generation. Backspace and Ctrl-U edit the line.
Kernel command line (`APPEND="..."` or the GRUB entry): `ctx=1024 temp=0.7
topk=40 topp=0.9 rep=1.1 max=256 seed=1 simd=ssse3 smp=4 tcg=0|1`.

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
kernel/
  kmain.c              bring-up sequence
  multiboot.c          MB1/MB2 memory map, modules, command line
  mem.c                memory ranges + deterministic bump allocator (mark/release)
  console.c            VGA + COM1 mirrored output, merged serial/PS2 line input
  agent.c              User -> Agent loop, chat template, streaming, telemetry
  lib.c kfmt.c         memcpy/memset/..., printf, expf/exp/log/pow/sincos, RNG
  model_blob.S         .incbin of the embedded GGUF
drivers/               vga.c (0xB8000, status bar, HW cursor, UTF-8->CP437),
                       serial.c (16550 @ 0x3F8), keyboard.c (i8042, set 1)
nn/
  bitnet.c             forward pass, KV cache, int8 LM head, sampler
  tokenizer.c          byte-level BPE (GPT-2/LLaMA-3), LLaMA-3 pre-tokenizer
  gguf.c               zero-copy GGUF v2/v3 reader
  ops.c                SIMD dispatch, scalar reference kernels, boot self-test
scripts/               bpe.py, train_tiny.py, export_gguf.py, gguf_inspect.py,
                       fetch_2b.sh, qemu_chat_test.py, qemu_vga_test.py,
                       host/host_main.c (same engine as a Linux binary)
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
make check                                     # host harness: SIMD self-test + generation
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

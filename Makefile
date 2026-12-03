# UniBit - freestanding x86_64 BitNet b1.58 unikernel
#
#   make                 kernel with the embedded tiny model  (build/unibit.elf)
#   make run             QEMU window (VGA + PS/2) mirrored on this terminal (serial)
#   make run-nographic   headless: serial console only
#   make iso / run-iso   GRUB Multiboot2 bootable ISO (BIOS + UEFI if available)
#   make run-2b          BitNet-b1.58-2B-4T GGUF as a multiboot module (-initrd)
#   make iso-2b          ISO with the 2B model packed as a module2
#   make host            hosted test harness: build/bitnet_host model.gguf ...
#   make model           (re)export models/tiny/tiny.gguf from the training checkpoint
#   make fetch-2b        download microsoft/bitnet-b1.58-2B-4T-gguf (~1.2 GB)
#
# Options: EMBED=<gguf|none>  CPU=<qemu cpu model>  SMP=<vcpus>  MEM=<size>
#          APPEND="ctx=1024 temp=0.7 smp=4 simd=ssse3 seed=1"

# ---- toolchain: prefer a cross compiler, fall back to the host gcc ----------
CROSS   ?= $(shell command -v x86_64-elf-gcc >/dev/null 2>&1 && echo x86_64-elf-)
CC      := $(CROSS)gcc
LD      := $(CROSS)ld
OBJCOPY := $(if $(CROSS),$(CROSS)objcopy,objcopy)
HOSTCC  ?= gcc
PYTHON  ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

BUILD   := build
EMBED   ?= models/tiny/tiny.gguf
MODEL2B ?= models/dl/ggml-model-i2_s.gguf

CFLAGS := -std=c11 -O2 -g -Wall -Wextra -Werror=implicit-function-declaration \
          -ffreestanding -nostdlib -fno-builtin -fno-stack-protector \
          -fno-pic -fno-pie -mno-red-zone -mcmodel=small -march=x86-64 -mtune=generic \
          -mno-avx -mno-avx2 -msse2 -fno-asynchronous-unwind-tables \
          -fcf-protection=none -fno-tree-loop-distribute-patterns -I.
ASFLAGS := -g -Wa,--noexecstack -Wa,-I$(BUILD) -fno-pic
LDFLAGS := -nostdlib -static -no-pie -T linker.ld -z max-page-size=0x1000 \
           -z noexecstack --no-warn-rwx-segments

C_SRCS := kernel/kmain.c kernel/agent.c kernel/console.c kernel/lib.c kernel/kfmt.c \
          kernel/mem.c kernel/multiboot.c kernel/kplat.c \
          arch/x86_64/cpu.c arch/x86_64/idt.c arch/x86_64/smp.c arch/x86_64/paging.c \
          drivers/serial.c drivers/vga.c drivers/font8x16.c drivers/keyboard.c drivers/pci.c drivers/nic.c drivers/e1000.c drivers/alx.c drivers/rtl8169.c drivers/xhci.c drivers/usbnet.c drivers/usbkbd.c \
          net/crypto.c net/tls.c net/http.c net/web.c net/stack.c net/calc.c \
          nn/bitnet.c nn/tokenizer.c nn/gguf.c nn/ops.c
S_SRCS := boot/boot.S arch/x86_64/isr.S arch/x86_64/simd.S arch/x86_64/trampoline.S \
          kernel/model_blob.S

OBJS := $(patsubst %.c,$(BUILD)/%.o,$(C_SRCS)) $(patsubst %.S,$(BUILD)/%.o,$(S_SRCS))
DEPS := $(OBJS:.o=.d)

# ---- QEMU: KVM when available, otherwise TCG with a full-featured CPU --------
KVM_OK := $(shell [ -r /dev/kvm ] && [ -w /dev/kvm ] && echo 1)
ifeq ($(KVM_OK),1)
  CPU   ?= host
  ACCEL := -accel kvm -cpu $(CPU)
else
  CPU   ?= max
  ACCEL := -accel tcg,thread=multi,tb-size=512 -cpu $(CPU)
endif
SMP     ?= $(shell nproc)
MEM     ?= 1G
APPEND  ?=
NIC     ?= -nic user,model=e1000
QEMU    := qemu-system-x86_64 -machine pc $(ACCEL) -smp $(SMP) -m $(MEM) -no-reboot \
           -device isa-debug-exit,iobase=0xf4,iosize=0x04 $(NIC)

.PHONY: ft-data ft-train ft-model all run run-nographic iso run-iso run-2b iso-2b run-iso-2b host model \
        fetch-2b train clean distclean check web-host net-test usb

all: $(BUILD)/unibit.elf $(BUILD)/unibit32.elf

# ---- kernel ----------------------------------------------------------------
# remember which model was embedded so switching EMBED= re-embeds even when the
# old copy is newer than the new source
$(BUILD)/embed.path: FORCE | $(BUILD)
	@echo '$(EMBED)' | cmp -s - $@ || echo '$(EMBED)' > $@
FORCE:

$(BUILD)/embedded.gguf: $(if $(filter none,$(EMBED)),,$(EMBED)) $(BUILD)/embed.path | $(BUILD)
ifeq ($(EMBED),none)
	@: > $@
else
	@test -f "$(EMBED)" || { echo "error: $(EMBED) missing - run 'make model' (or EMBED=none)"; exit 1; }
	cp $(EMBED) $@
endif

$(BUILD)/kernel/model_blob.o: $(BUILD)/embedded.gguf

$(BUILD)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/%.o: %.S
	@mkdir -p $(dir $@)
	$(CC) $(ASFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/unibit.elf: $(OBJS) linker.ld
	$(LD) $(LDFLAGS) -o $@ $(OBJS)
	@size $@

# QEMU's built-in multiboot loader only accepts 32-bit ELF images
$(BUILD)/unibit32.elf: $(BUILD)/unibit.elf
	$(OBJCOPY) -O elf32-i386 $< $@

$(BUILD):
	@mkdir -p $@

# ---- ISO images (GRUB, Multiboot2) -----------------------------------------
$(BUILD)/unibit.iso: $(BUILD)/unibit.elf boot/grub.cfg
	rm -rf $(BUILD)/iso && mkdir -p $(BUILD)/iso/boot/grub
	cp $(BUILD)/unibit.elf $(BUILD)/iso/boot/unibit.elf
	cp boot/grub.cfg $(BUILD)/iso/boot/grub/grub.cfg
	grub-mkrescue -o $@ $(BUILD)/iso 2>/dev/null

$(BUILD)/unibit-2b.iso: $(BUILD)/unibit.elf boot/grub-2b.cfg $(MODEL2B)
	rm -rf $(BUILD)/iso2b && mkdir -p $(BUILD)/iso2b/boot/grub
	cp $(BUILD)/unibit.elf $(BUILD)/iso2b/boot/unibit.elf
	cp boot/grub-2b.cfg $(BUILD)/iso2b/boot/grub/grub.cfg
	ln -f $(MODEL2B) $(BUILD)/iso2b/boot/model.gguf 2>/dev/null || cp $(MODEL2B) $(BUILD)/iso2b/boot/model.gguf
	grub-mkrescue -o $@ $(BUILD)/iso2b 2>/dev/null

# copy-onto-a-stick layout: nothing is formatted or erased. Copy the contents
# of build/usb/ to the root of any FAT32 USB stick and boot it in UEFI mode.
usb: $(BUILD)/unibit.elf boot/grub-usb.cfg $(MODEL2B)
	rm -rf $(BUILD)/usb && mkdir -p $(BUILD)/usb/EFI/BOOT $(BUILD)/usb/unibit
	grub-mkstandalone -O x86_64-efi -o $(BUILD)/usb/EFI/BOOT/BOOTX64.EFI \
	    --modules="part_gpt part_msdos fat search search_fs_file multiboot2 efi_gop all_video" \
	    "boot/grub/grub.cfg=boot/grub-usb.cfg"
	cp $(BUILD)/unibit.elf $(BUILD)/usb/unibit/unibit.elf
	ln -f $(MODEL2B) $(BUILD)/usb/unibit/model.gguf 2>/dev/null || cp $(MODEL2B) $(BUILD)/usb/unibit/model.gguf
	@echo "copy everything in $(BUILD)/usb/ to the root of a FAT32 USB stick (existing files stay)"

iso: $(BUILD)/unibit.iso
iso-2b: $(BUILD)/unibit-2b.iso

# ---- run -------------------------------------------------------------------
run: all
	$(QEMU) -kernel $(BUILD)/unibit32.elf -append "$(APPEND)" -serial mon:stdio

run-nographic: all
	$(QEMU) -kernel $(BUILD)/unibit32.elf -append "$(APPEND)" -nographic

run-iso: iso
	$(QEMU) -cdrom $(BUILD)/unibit.iso -serial mon:stdio

run-2b: MEM = 4G
run-2b: all
	@test -f "$(MODEL2B)" || { echo "error: $(MODEL2B) missing - run 'make fetch-2b'"; exit 1; }
	$(QEMU) -kernel $(BUILD)/unibit32.elf -initrd $(MODEL2B) -append "$(APPEND)" -nographic

run-iso-2b: MEM = 4G
run-iso-2b: iso-2b
	$(QEMU) -cdrom $(BUILD)/unibit-2b.iso -serial mon:stdio

# ---- hosted test harness (same nn/ + simd.S code, Linux userspace) ----------
host: $(BUILD)/bitnet_host
$(BUILD)/bitnet_host: scripts/host/host_main.c nn/*.c nn/*.h kernel/kfmt.c arch/x86_64/simd.S | $(BUILD)
	$(HOSTCC) -O2 -g -std=gnu11 -Wall -DUNIBIT_HOSTED -I. -o $@ scripts/host/host_main.c nn/bitnet.c \
		nn/tokenizer.c nn/gguf.c nn/ops.c kernel/kfmt.c arch/x86_64/simd.S -lpthread

# TLS / HTTP / web tool on Linux sockets (same net/ code as the kernel)
NET_SRCS := net/crypto.c net/tls.c net/http.c net/web.c
web-host: $(BUILD)/web_host
$(BUILD)/web_host: scripts/host/web_host.c scripts/host/net_host.c $(NET_SRCS) net/*.h kernel/kfmt.c | $(BUILD)
	$(HOSTCC) -O2 -g -std=gnu11 -Wall -Wextra -DUNIBIT_HOSTED -I. -o $@ scripts/host/web_host.c \
		scripts/host/net_host.c $(NET_SRCS) kernel/kfmt.c

check: host web-host all
	$(BUILD)/web_host selftest
	$(BUILD)/bitnet_host $(EMBED) --selftest -n 40 -t 0

# boots the kernel against local HTTP + TLS 1.3 servers (LOSS=N drops ~1/N frames)
net-test: all
	$(PYTHON) scripts/qemu_net_test.py $(if $(LOSS),--loss $(LOSS))

# ---- models ----------------------------------------------------------------
model:
	$(PYTHON) -I scripts/export_gguf.py

train:
	$(PYTHON) -I scripts/train_tiny.py --resume

# fine-tune the tiny model on web text (wiki science/maths/survival, code, stories)
FT_STEPS ?= 3000
FT_PROMPTS := --prompt "Once upon a time" --prompt "To survive in the wild" \
              --prompt "Photosynthesis is" --prompt "def fib(n):"
ft-data:
	$(PYTHON) -I scripts/fetch_corpus.py
	$(PYTHON) -I scripts/prepare_ft.py

ft-train:
	$(PYTHON) -I scripts/train_tiny.py --out models/tiny_ft --lr 1e-3 --warm 100 \
	    --steps $(FT_STEPS) $(FT_PROMPTS) \
	    $(if $(wildcard models/tiny_ft/ckpt.npz),--resume,--init models/tiny/ckpt.npz)

ft-model:
	$(PYTHON) -I scripts/export_gguf.py models/tiny_ft/ckpt.npz models/tiny/tok.json models/tiny_ft/tiny_ft.gguf

fetch-2b:
	scripts/fetch_2b.sh $(MODEL2B)

clean:
	rm -rf $(BUILD)

distclean: clean
	rm -rf .venv

-include $(DEPS)

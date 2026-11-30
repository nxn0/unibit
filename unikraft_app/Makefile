# UniBit on Unikraft: the same nn/ BitNet engine + trained TinyStories model,
# built as a Unikraft (KVM platform, nolibc) application.
#
#   make            configure (first time) + build build/unibit_qemu-x86_64
#   make run        QEMU window (VGA) + serial on this terminal
#   make run-nographic
UK_ROOT  ?= $(CURDIR)/../../unikraft
UK_APP   ?= $(CURDIR)
MODEL    ?= $(CURDIR)/../models/tiny/tiny.gguf
IMAGE    := $(UK_APP)/build/unibit_qemu-x86_64
SMP_ARGS :=
KVM_OK   := $(shell [ -r /dev/kvm ] && [ -w /dev/kvm ] && echo 1)
ACCEL    := $(if $(KVM_OK),-accel kvm -cpu host,-accel tcg -cpu max)
QEMU     := qemu-system-x86_64 $(ACCEL) -m 256M -no-reboot \
            -device isa-debug-exit,iobase=0xf4,iosize=0x04 -kernel $(IMAGE)

.PHONY: all defconfig build run run-nographic clean properclean

all: build

$(UK_APP)/.config: defconfig
	$(MAKE) -C $(UK_ROOT) A=$(UK_APP) UK_DEFCONFIG=$(UK_APP)/defconfig defconfig

defconfig:
	$(MAKE) -C $(UK_ROOT) A=$(UK_APP) UK_DEFCONFIG=$(UK_APP)/defconfig defconfig

build: $(UK_APP)/.config
	@test -f "$(MODEL)" || { echo "error: $(MODEL) missing (run 'make model' in ..)"; exit 1; }
	$(MAKE) -C $(UK_ROOT) A=$(UK_APP) UNIBIT_MODEL_DIR=$(dir $(MODEL)) -j$$(nproc)

run: build
	$(QEMU) -serial mon:stdio

run-nographic: build
	$(QEMU) -nographic

clean:
	$(MAKE) -C $(UK_ROOT) A=$(UK_APP) clean

properclean:
	$(MAKE) -C $(UK_ROOT) A=$(UK_APP) properclean

UK_ROOT ?= $(CURDIR)/../unikraft
UK_APP  ?= $(CURDIR)

.PHONY: all defconfig build run run-headless clean

all: build

defconfig:
	$(MAKE) -C $(UK_ROOT) A=$(UK_APP) UK_DEFCONFIG=$(UK_APP)/defconfig defconfig

build:
	@if [ ! -f $(UK_APP)/.config ]; then $(MAKE) defconfig; fi
	$(MAKE) -C $(UK_ROOT) A=$(UK_APP) -j$$(nproc)

run: build
	qemu-system-x86_64 \
		-kernel $(UK_APP)/build/bitnet_unikernel_qemu-x86_64 \
		-m 256M \
		-cpu max \
		-display gtk \
		-serial stdio \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04

run-headless: build
	qemu-system-x86_64 \
		-kernel $(UK_APP)/build/bitnet_unikernel_qemu-x86_64 \
		-m 256M \
		-cpu max \
		-nographic \
		-no-reboot \
		-append "bitnet --exit" \
		-device isa-debug-exit,iobase=0xf4,iosize=0x04

clean:
	$(MAKE) -C $(UK_ROOT) A=$(UK_APP) properclean

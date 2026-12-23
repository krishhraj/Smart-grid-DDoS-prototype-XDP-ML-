# Build the XDP program for the host architecture (Ubuntu ARM64 or x86_64).
BPF_ARCH := $(shell uname -m | sed -e 's/x86_64/x86/' -e 's/aarch64/arm64/')
CLANG    ?= clang
MULTIARCH := $(shell cc -print-multiarch 2>/dev/null || echo $(shell uname -m)-linux-gnu)
INCLUDES := -I/usr/include/$(MULTIARCH)
CFLAGS   := -O2 -g -target bpf $(INCLUDES) -D__TARGET_ARCH_$(BPF_ARCH)

all: xdp_filter.o

xdp_filter.o: xdp_filter.c
	$(CLANG) $(CFLAGS) -c $< -o $@

clean:
	rm -f xdp_filter.o

.PHONY: all clean

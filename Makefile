NVCC      ?= nvcc
NVCCFLAGS ?= -O3 -std=c++11 -Xcompiler -fopenmp

SRC := $(shell find src -name "*.cu")
HDR := $(shell find src -name "*.h")

classifier: $(SRC) $(HDR)
	$(NVCC) $(NVCCFLAGS) -Isrc/common $(SRC) -o $@

clean:
	rm -f classifier

.PHONY: clean
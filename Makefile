NVCC      ?= nvcc
NVCCFLAGS ?= -O3 -std=c++11 -Xcompiler -fopenmp

SRC := $(wildcard src/*.cu src/*/*.cu)

classifier: $(SRC) $(wildcard src/common/*.h)
	$(NVCC) $(NVCCFLAGS) -Isrc/common $(SRC) -o $@

clean:
	rm -f classifier

.PHONY: clean

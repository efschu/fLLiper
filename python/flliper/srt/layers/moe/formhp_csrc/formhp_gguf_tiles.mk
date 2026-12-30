# formhp_gguf_tiles: the routed experts of a prompt from IQ1_S / IQ2_XXS blocks on fp16 tensor cores (expfmt/kernel_impl/gguf_tiles.py builds through this into a writable cache dir):
#   make -C <this dir> -f formhp_gguf_tiles.mk GT_SO=/cache/libformhp_gguf_tiles.so /cache/libformhp_gguf_tiles.so
#   make -C <this dir> -f formhp_gguf_tiles.mk GT_SIM_SO=/cache/libformhp_gguf_tiles_sim.so /cache/libformhp_gguf_tiles_sim.so
NVCC ?= /usr/local/cuda/bin/nvcc
CXX  ?= g++
ARCH ?= -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120
STD  := -std=c++17
# a test names what ptxas says of the kernels: GT_EXTRA="-Xptxas -v"
GT_EXTRA ?=
GT_SO ?= libformhp_gguf_tiles.so
GT_SIM_SO ?= libformhp_gguf_tiles_sim.so
HEADERS := formhp_gguf_tiles.cuh ../../../../jit_kernel/csrc/gguf_llama_mmq/ggml/src/ggml-common.h

all: $(GT_SO) $(GT_SIM_SO)

$(GT_SO): formhp_gguf_tiles.cu $(HEADERS)
	$(NVCC) $(STD) $(ARCH) -O3 -Xptxas -Werror -Werror all-warnings $(GT_EXTRA) -shared -Xcompiler -fPIC $< -o $@

$(GT_SIM_SO): formhp_gguf_tiles_sim.cpp $(HEADERS)
	$(CXX) $(STD) -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-unused-variable -Wno-strict-aliasing -fno-strict-aliasing -fPIC -shared $< -o $@

clean:
	rm -f libformhp_gguf_tiles.so libformhp_gguf_tiles_sim.so

# formhp_gguf_wide: the routed experts of a decode round of several rows on a 5090 (expfmt/kernel_impl/gguf_wide.py builds through this into a writable cache dir):
#   make -C <this dir> -f formhp_gguf_wide.mk GW_SO=/cache/libformhp_gguf_wide.so /cache/libformhp_gguf_wide.so
#   make -C <this dir> -f formhp_gguf_wide.mk GW_SIM_SO=/cache/libformhp_gguf_wide_sim.so /cache/libformhp_gguf_wide_sim.so
NVCC ?= /usr/local/cuda/bin/nvcc
CXX  ?= g++
ARCH ?= -gencode arch=compute_120,code=sm_120
STD  := -std=c++17
GW_EXTRA ?=
GW_SO ?= libformhp_gguf_wide.so
GW_SIM_SO ?= libformhp_gguf_wide_sim.so
HEADERS := formhp_gguf_wide.cuh formhp_gguf_card.cuh formhp_gguf_routed.cuh formhp_gguf_routed_steps.cuh ../../../../jit_kernel/csrc/gguf_llama_mmq/ggml/src/ggml-common.h

all: $(GW_SO) $(GW_SIM_SO)

$(GW_SO): formhp_gguf_wide.cu $(HEADERS)
	$(NVCC) $(STD) $(ARCH) -O3 -Xptxas -Werror -Werror all-warnings $(GW_EXTRA) -shared -Xcompiler -fPIC $< -o $@

$(GW_SIM_SO): formhp_gguf_wide_sim.cpp formhp_gguf_routed_sim.cpp formhp_gguf_unpack.cuh $(HEADERS)
	$(CXX) $(STD) -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-unused-variable -Wno-strict-aliasing -fno-strict-aliasing -fPIC -shared $< -o $@

clean:
	rm -f libformhp_gguf_wide.so libformhp_gguf_wide_sim.so

# formhp_gguf_routed: the routed experts of a decode round from IQ1_S / IQ2_XXS blocks (expfmt/kernel_impl/gguf_routed.py builds through this into a writable cache dir):
#   make -C <this dir> -f formhp_gguf_routed.mk GR_SO=/cache/libformhp_gguf_routed.so /cache/libformhp_gguf_routed.so
#   make -C <this dir> -f formhp_gguf_routed.mk GR_SIM_SO=/cache/libformhp_gguf_routed_sim.so /cache/libformhp_gguf_routed_sim.so
NVCC ?= /usr/local/cuda/bin/nvcc
CXX  ?= g++
ARCH ?= -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120
STD  := -std=c++17
# a test names what ptxas says of the kernels: GR_EXTRA="-Xptxas -v"
GR_EXTRA ?=
GR_SO ?= libformhp_gguf_routed.so
GR_SIM_SO ?= libformhp_gguf_routed_sim.so
HEADERS := formhp_gguf_routed.cuh formhp_gguf_routed_steps.cuh formhp_gguf_unpack.cuh ../../../../jit_kernel/csrc/gguf_llama_mmq/ggml/src/ggml-common.h

all: $(GR_SO) $(GR_SIM_SO)

$(GR_SO): formhp_gguf_routed.cu $(HEADERS)
	$(NVCC) $(STD) $(ARCH) -O3 -Xptxas -Werror -Werror all-warnings $(GR_EXTRA) -shared -Xcompiler -fPIC $< -o $@

$(GR_SIM_SO): formhp_gguf_routed_sim.cpp $(HEADERS)
	$(CXX) $(STD) -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-unused-variable -Wno-strict-aliasing -fno-strict-aliasing -fPIC -shared $< -o $@

clean:
	rm -f libformhp_gguf_routed.so libformhp_gguf_routed_sim.so

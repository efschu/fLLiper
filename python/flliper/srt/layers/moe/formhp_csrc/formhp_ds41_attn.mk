# formhp_ds41_attn: a DeepSeek-V4.1 prompt's attention (models/deepseek_v41_prompt_attn.py builds through this into a writable cache dir):
#   make -C <this dir> -f formhp_ds41_attn.mk DA_SO=/cache/libformhp_ds41_attn.so /cache/libformhp_ds41_attn.so
#   make -C <this dir> -f formhp_ds41_attn.mk DA_SIM_SO=/cache/libformhp_ds41_attn_sim.so /cache/libformhp_ds41_attn_sim.so
NVCC ?= /usr/local/cuda/bin/nvcc
CXX  ?= g++
ARCH ?= -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120
STD  := -std=c++17
# a test names what ptxas says of the kernels: DA_EXTRA="-Xptxas -v"
DA_EXTRA ?=
DA_SO ?= libformhp_ds41_attn.so
DA_SIM_SO ?= libformhp_ds41_attn_sim.so

all: $(DA_SO) $(DA_SIM_SO)

$(DA_SO): formhp_ds41_attn.cu formhp_ds41_attn.cuh formhp_ds41_round.cuh formhp_ds41_streams.cuh
	$(NVCC) $(STD) $(ARCH) -O3 -Xptxas -Werror -Werror all-warnings -Xcompiler -Wall,-Wextra,-Werror $(DA_EXTRA) -shared -Xcompiler -fPIC $< -o $@

$(DA_SIM_SO): formhp_ds41_attn_sim.cpp formhp_ds41_attn.cuh formhp_ds41_round.cuh formhp_ds41_attn_sm70.cuh formhp_ds41_streams.cuh formhp_host_sim.h
	$(CXX) $(STD) -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-strict-aliasing -fno-strict-aliasing -pthread -fPIC -shared $< -o $@

clean:
	rm -f libformhp_ds41_attn.so libformhp_ds41_attn_sim.so

# formhp_ds41_small: the small launches of a DeepSeek-V4.1 round's compression and search (models/deepseek_v41_small.py builds through this into a writable cache dir):
#   make -C <this dir> -f formhp_ds41_small.mk DS_SO=/cache/libformhp_ds41_small.so /cache/libformhp_ds41_small.so
#   make -C <this dir> -f formhp_ds41_small.mk DS_SIM_SO=/cache/libformhp_ds41_small_sim.so /cache/libformhp_ds41_small_sim.so
NVCC ?= /usr/local/cuda/bin/nvcc
CXX  ?= g++
ARCH ?= -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120
STD  := -std=c++17
# a test names what ptxas says of the kernels: DS_EXTRA="-Xptxas -v"
DS_EXTRA ?=
DS_SO ?= libformhp_ds41_small.so
DS_SIM_SO ?= libformhp_ds41_small_sim.so

all: $(DS_SO) $(DS_SIM_SO)

$(DS_SO): formhp_ds41_small.cu formhp_ds41_small.cuh
	$(NVCC) $(STD) $(ARCH) -O3 -Xptxas -Werror -Werror all-warnings -Xcompiler -Wall,-Wextra,-Werror $(DS_EXTRA) -shared -Xcompiler -fPIC $< -o $@

$(DS_SIM_SO): formhp_ds41_small_sim.cpp formhp_ds41_small.cuh formhp_host_sim.h
	$(CXX) $(STD) -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-strict-aliasing -fno-strict-aliasing -pthread -fPIC -shared $< -o $@

clean:
	rm -f libformhp_ds41_small.so libformhp_ds41_small_sim.so

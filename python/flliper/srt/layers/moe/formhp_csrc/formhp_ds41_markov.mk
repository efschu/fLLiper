# formhp_ds41_markov: one step of the drafter's head of DeepSeek-V4.1 (models/deepseek_v41_markov.py builds through this into a writable cache dir):
#   make -C <this dir> -f formhp_ds41_markov.mk DM_SO=/cache/libformhp_ds41_markov.so /cache/libformhp_ds41_markov.so
#   make -C <this dir> -f formhp_ds41_markov.mk DM_SIM_SO=/cache/libformhp_ds41_markov_sim.so /cache/libformhp_ds41_markov_sim.so
NVCC ?= /usr/local/cuda/bin/nvcc
CXX  ?= g++
ARCH ?= -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120
STD  := -std=c++17
# a test names what ptxas says of the kernels: DM_EXTRA="-Xptxas -v"
DM_EXTRA ?=
DM_SO ?= libformhp_ds41_markov.so
DM_SIM_SO ?= libformhp_ds41_markov_sim.so

all: $(DM_SO) $(DM_SIM_SO)

$(DM_SO): formhp_ds41_markov.cu formhp_ds41_markov.cuh
	$(NVCC) $(STD) $(ARCH) -O3 -Xptxas -Werror -Werror all-warnings -Xcompiler -Wall,-Wextra,-Werror $(DM_EXTRA) -shared -Xcompiler -fPIC $< -o $@

$(DM_SIM_SO): formhp_ds41_markov_sim.cpp formhp_ds41_markov.cuh formhp_host_sim.h
	$(CXX) $(STD) -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-strict-aliasing -fno-strict-aliasing -pthread -fPIC -shared $< -o $@

clean:
	rm -f libformhp_ds41_markov.so libformhp_ds41_markov_sim.so

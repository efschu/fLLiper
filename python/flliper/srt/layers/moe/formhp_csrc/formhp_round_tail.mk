# formhp-pkgb-1027: the decode round tail (formhp_round_tail.py builds through this into a writable cache dir):
#   make -C <this dir> -f formhp_round_tail.mk RT_SO=/cache/libformhp_round_tail.so /cache/libformhp_round_tail.so
#   make -C <this dir> -f formhp_round_tail.mk RT_SIM_SO=/cache/libformhp_round_tail_sim.so /cache/libformhp_round_tail_sim.so
NVCC ?= /usr/local/cuda/bin/nvcc
CXX  ?= g++
ARCH ?= -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120
STD  := -std=c++17
# formhp-tailgather-1028: the tests' mutant builds pass RT_EXTRA=-DRT_TG_MUTANT_... (never set by the loader)
RT_EXTRA ?=

RT_SO ?= libformhp_round_tail.so
RT_SIM_SO ?= libformhp_round_tail_sim.so

all: $(RT_SO) $(RT_SIM_SO)

$(RT_SO): formhp_round_tail.cu formhp_round_tail_common.h
	$(NVCC) $(STD) $(ARCH) -O2 -Xptxas -Werror -Werror all-warnings -Xcompiler -Wall,-Wextra,-Werror -shared -Xcompiler -fPIC $< -o $@

$(RT_SIM_SO): formhp_round_tail_sim.cpp formhp_round_tail_common.h
	$(CXX) $(STD) $(RT_EXTRA) -O2 -Wall -Wextra -Werror -fPIC -shared $< -o $@

clean:
	rm -f libformhp_round_tail.so libformhp_round_tail_sim.so

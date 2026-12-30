# SPDX-License-Identifier: Apache-2.0
# nemochonk-1223 FORMHP-COLLECT-WINDOW: the answers of a prefill window collected in calls for whole pieces of it (formhp_collect.h). formhp_pfcpp.build_library builds through this into
# a writable cache dir, layers/moe/formhp_collect_window.py loads the result with ctypes:
#   make -C <this dir> -f formhp_collect.mk COL_SO=/cache/libformhp_collect.so /cache/libformhp_collect.so
#   make -C <this dir> -f formhp_collect.mk COL_SIM_SO=/cache/libformhp_collect_sim.so /cache/libformhp_collect_sim.so
# Its own makefile: every other library hashes the main Makefile, a target here does not rebuild them.
NVCC ?= /usr/local/cuda/bin/nvcc
CXX  ?= g++
ARCH ?= -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120
STD  := -std=c++17
# the tests' mutant builds (never set by the loader)
COL_EXTRA ?=

COL_SO ?= libformhp_collect.so
$(COL_SO): formhp_collect.cu formhp_collect.h formhp_pf_common.h
	$(NVCC) $(STD) $(ARCH) -O2 -Xptxas -Werror -Werror all-warnings -Xcompiler -Wall,-Wextra,-Werror,-fno-fast-math -shared -Xcompiler -fPIC $< -o $@

# the same contract over host memory, a thread per seat as its stream (CPU ranks, the CPU tests)
COL_SIM_SO ?= libformhp_collect_sim.so
$(COL_SIM_SO): formhp_collect_sim.cpp formhp_collect.h formhp_pf_common.h
	$(CXX) $(STD) $(COL_EXTRA) -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -pthread -fPIC -shared $< -o $@

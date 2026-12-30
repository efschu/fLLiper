# SPDX-License-Identifier: Apache-2.0
# nemochonk-1224 FORMHP-SEND-WINDOW: the requests of a prefill window queued in calls for whole pieces of it (formhp_send.h). formhp_pfcpp.build_library builds through this into
# a writable cache dir, layers/moe/formhp_send_window.py loads the result with ctypes:
#   make -C <this dir> -f formhp_send.mk SND_SO=/cache/libformhp_send.so /cache/libformhp_send.so
#   make -C <this dir> -f formhp_send.mk SND_SIM_SO=/cache/libformhp_send_sim.so /cache/libformhp_send_sim.so
# Its own makefile: every other library hashes the main Makefile, a target here does not rebuild them.
NVCC ?= /usr/local/cuda/bin/nvcc
CXX  ?= g++
ARCH ?= -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120
STD  := -std=c++17
# the tests' mutant builds (never set by the loader)
SND_EXTRA ?=

SND_SO ?= libformhp_send.so
$(SND_SO): formhp_send.cu formhp_send.h formhp_pf_common.h ../../../../jit_kernel/csrc/moe/seat_rows_put.cuh
	$(NVCC) $(STD) $(ARCH) -O2 -Xptxas -Werror -Werror all-warnings -Xcompiler -Wall,-Wextra,-Werror,-fno-fast-math -shared -Xcompiler -fPIC $< -o $@

# the same contract over host memory, a thread per seat as its stream (CPU ranks, the CPU tests)
SND_SIM_SO ?= libformhp_send_sim.so
$(SND_SIM_SO): formhp_send_sim.cpp formhp_send.h formhp_pf_common.h
	$(CXX) $(STD) $(SND_EXTRA) -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -pthread -fPIC -shared $< -o $@

# Form B spin-door runtime (WP15 part A). Compile/link only here; the selftest runs in a gpuq window.
NVCC ?= /usr/local/cuda/bin/nvcc
CXX  ?= g++
ARCH ?= -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120
STD  := -std=c++17
WARN := -Wall -Wextra -Werror

# POLLER_SO lets the Python loader (formhp_door_runtime.py) build into a writable cache dir:
#   make -C <this dir> POLLER_SO=/cache/libformhp_door_poller.so /cache/libformhp_door_poller.so
POLLER_SO ?= libformhp_door_poller.so

# GRAPH_SO (formhp-v-1025): the door kernels + the exchange kernels as ONE shared library the Python capture code loads with ctypes
# (formhp_graph_ops.py builds it into a writable cache dir the same way as the poller):
#   make -C <this dir> GRAPH_SO=/cache/libformhp_graph_kernels.so /cache/libformhp_graph_kernels.so
GRAPH_SO ?= libformhp_graph_kernels.so

# DOOR_ROWS_MAX (formhp-sitze16-1110, review A2): the row bound of the door/exchange kernels' row list = formhp_rows.DOOR_ADAPTER_MAX_ROWS. The Python builders pass
# DOOR_ROWS_MAX=<n> from that constant; empty = the header's fall-back (the same number, pinned by a test).
DOOR_ROWS_MAX ?=
DOOR_ROWS_DEF := $(if $(DOOR_ROWS_MAX),-DFORMHP_DOOR_ROWS_MAX=$(DOOR_ROWS_MAX),)

all: $(POLLER_SO) $(GRAPH_SO) $(PF_SO) $(PF_SIM_SO) $(PFFP4_SO) formhp_door_kernels.o formhp_xchg_kernels.o formhp_door_gpu_selftest formhp_door_gpu_selftest_nofence

$(POLLER_SO): formhp_door_poller.cpp formhp_door_poller.hpp formhp_door_common.h ../formhp_door_protocol.h
	$(CXX) $(STD) -O2 $(WARN) -pthread -fPIC -shared $< -o $@

formhp_door_kernels.o: formhp_door_kernels.cu formhp_door_kernels.cuh formhp_door_device.cuh formhp_door_common.h ../formhp_door_protocol.h
	$(NVCC) $(STD) $(ARCH) $(DOOR_ROWS_DEF) -Xptxas -Werror -Werror all-warnings -c $< -o $@

formhp_xchg_kernels.o: formhp_xchg_kernels.cu formhp_round_tally.cuh formhp_door_kernels.cuh formhp_door_device.cuh formhp_door_common.h ../formhp_door_protocol.h
	$(NVCC) $(STD) $(ARCH) $(DOOR_ROWS_DEF) -Xptxas -Werror -Werror all-warnings -c $< -o $@

$(GRAPH_SO): formhp_door_kernels.cu formhp_xchg_kernels.cu formhp_round_tally.cuh formhp_door_kernels.cuh formhp_door_device.cuh formhp_door_common.h ../formhp_door_protocol.h
	$(NVCC) $(STD) $(ARCH) $(DOOR_ROWS_DEF) -O2 -Xptxas -Werror -Werror all-warnings -shared -Xcompiler -fPIC formhp_door_kernels.cu formhp_xchg_kernels.cu -o $@

# PFFP4_SO (formhp-pffp4-1026): the prefill cold experts straight from their NVFP4 bytes on the FP4 tensor cores (Basalt
# moe_fp4.cu, MIT). sm_120a carries the code (mma kind::mxf4nvf4 is arch-specific); sm_86 builds the same source with empty
# kernels, so one library loads on every card and formhp_pffp4_device_supported() names who can run it:
#   make -C <this dir> PFFP4_SO=/cache/libformhp_pffp4.so /cache/libformhp_pffp4.so
PFFP4_SO ?= libformhp_pffp4.so
PFFP4_ARCH ?= -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120a,code=sm_120a
$(PFFP4_SO): formhp_pffp4_kernels.cu
	$(NVCC) $(STD) $(PFFP4_ARCH) -O3 -Xptxas -Werror -Werror all-warnings -shared -Xcompiler -fPIC,-Wall,-Wextra,-Werror $< -o $@

# SIM_SO (formhp-v-1025): the exchange kernels over the host simulation of the CUDA primitives (formhp_host_sim.h): CPU tests only
SIM_SO ?= libformhp_xchg_sim.so
# SIM_DEFS (formhp-barput-1029): extra -D for a test build of the sim (the mutants -DFORMHP_TAIL_MUTANT=1 -DFORMHP_PUTGRID_MUTANT=1)
SIM_DEFS ?=
$(SIM_SO): formhp_xchg_sim.cpp formhp_xchg_kernels.cu formhp_round_tally.cuh formhp_door_kernels.cuh formhp_door_device.cuh formhp_host_sim.h ../formhp_door_protocol.h
	$(CXX) $(STD) -O1 -g -Wall -Wextra -Werror -Wno-unknown-pragmas -ffp-contract=off -pthread -fPIC -shared $(DOOR_ROWS_DEF) $(SIM_DEFS) $< -o $@

# DOOR_SIM_SO (formhp-cpucold2-1026): the door wait kernel over the host simulation: CPU tests only
DOOR_SIM_SO ?= libformhp_door_sim.so
$(DOOR_SIM_SO): formhp_door_sim.cpp formhp_door_kernels.cuh formhp_door_device.cuh formhp_host_sim.h formhp_door_common.h ../formhp_door_protocol.h
	$(CXX) $(STD) -O1 -g -Wall -Wextra -Werror -Wno-unknown-pragmas -pthread -fPIC -shared $(DOOR_ROWS_DEF) $< -o $@

# PF_SO (formhp-pfcpp-1026): the prefill window's per-layer control (fused classify, flag spin / header read off the compute stream), loaded
# by formhp_pfcpp.py with ctypes, built into a writable cache dir the same way as the graph library:
#   make -C <this dir> PF_SO=/cache/libformhp_pf.so /cache/libformhp_pf.so
PF_SO ?= libformhp_pf.so
$(PF_SO): formhp_pf.cu formhp_pf_common.h
	$(NVCC) $(STD) $(ARCH) -O2 -Xptxas -Werror -Werror all-warnings -Xcompiler -Wall,-Wextra,-Werror,-fno-fast-math -shared -Xcompiler -fPIC $< -o $@

# PF_SIM_SO (formhp-pfcpp-1026): the same contract for CPU tensors (CPU ranks, the CPU tests)
PF_SIM_SO ?= libformhp_pf_sim.so
$(PF_SIM_SO): formhp_pf_sim.cpp formhp_pf_common.h
	$(CXX) $(STD) -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fPIC -shared $< -o $@

formhp_door_gpu_selftest: formhp_door_gpu_selftest.cu formhp_door_kernels.cu formhp_door_poller.cpp
	$(NVCC) $(STD) $(ARCH) $(DOOR_ROWS_DEF) -O2 -Xcompiler -pthread $^ -o $@

# A/B for the store-kernel fence (see formhp-h-1025.md): only thread 0 releases at system scope
formhp_door_gpu_selftest_nofence: formhp_door_gpu_selftest.cu formhp_door_kernels.cu formhp_door_poller.cpp
	$(NVCC) $(STD) $(ARCH) $(DOOR_ROWS_DEF) -O2 -DFORMHP_STORE_FENCE_ALL_THREADS=0 -Xcompiler -pthread $^ -o $@

clean:
	rm -f *.so *.o formhp_door_gpu_selftest formhp_door_gpu_selftest_nofence

# ZC_SO (formhp-zc-1027): the zero-copy assist -- CPU-tier experts computed on a GPU straight from the pinned host arena (mapped
# device pointers), the CPU tier's own arithmetic (formhp_zc_math.cuh). Both card generations; no contraction beyond the explicit fma:
#   make -C <this dir> ZC_SO=/cache/libformhp_zc.so /cache/libformhp_zc.so
ZC_SO ?= libformhp_zc.so
ZC_ARCH ?= -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120
$(ZC_SO): formhp_zc_kernels.cu formhp_zc_math.cuh formhp_det_exp.h formhp_exprec_math.cuh
	$(NVCC) $(STD) $(ZC_ARCH) -O3 --fmad=false -prec-div=true -Xptxas -Werror -Werror all-warnings -shared -Xcompiler -fPIC,-Wall,-Wextra,-Werror $< -o $@

# ZC_SIM_SO (formhp-zc-1027): the same arithmetic on the host (CPU tests; bit-identical to the AVX2 door)
ZC_SIM_SO ?= libformhp_zc_sim.so
$(ZC_SIM_SO): formhp_zc_sim.cpp formhp_zc_math.cuh formhp_det_exp.h formhp_exprec_math.cuh
	$(CXX) $(STD) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math -fPIC -shared $< -o $@

# SWAP_SO (formhp-cppswap-1027): the swap engine -- a job's copies (staging gathers, slot <-> mailbox rows, landings, the exact-scale
# NaN rule, pad zeroing) on C++ lane threads with their own CUDA streams / events, no Python per copy (formhp_swap_engine.py loads it):
#   make -C <this dir> SWAP_SO=/cache/libformhp_swap_engine.so /cache/libformhp_swap_engine.so
SWAP_SO ?= libformhp_swap_engine.so
$(SWAP_SO): formhp_swap_engine.cpp formhp_swap_engine.h
	$(NVCC) $(STD) $(ARCH) -O2 -x cu -Xptxas -Werror -Werror all-warnings -Xcompiler -Wall,-Wextra,-Werror,-pthread -shared -Xcompiler -fPIC $< -o $@

# SWAP_CPU_SO (formhp-cppswap-1027): the same engine over host memory (CPU ranks, the CPU tests)
SWAP_CPU_SO ?= libformhp_swap_engine_cpu.so
$(SWAP_CPU_SO): formhp_swap_engine.cpp formhp_swap_engine.h
	$(CXX) $(STD) -O2 -DFORMHP_SWAP_CPU -Wall -Wextra -Werror -pthread -fPIC -shared $< -o $@

# EXPREC_SO (formhp-exprec-1029): the per-card / per-phase expert precision switch -- one GPU tier's routed experts in w4a4 or w4a8
# straight from its Marlin arena on the int8 tensor cores (formhp_exprec_kernels.cu, arithmetic formhp_exprec_math.cuh). Both card
# generations; no contraction beyond the explicit fma, FTZ off (the scale bits ride as fp32 values x 2^-105):
#   make -C <this dir> EXPREC_SO=/cache/libformhp_exprec.so /cache/libformhp_exprec.so
EXPREC_SO ?= libformhp_exprec.so
EXPREC_ARCH ?= -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120
$(EXPREC_SO): formhp_exprec_kernels.cu formhp_exprec_math.cuh formhp_exprec_args.h
	$(NVCC) $(STD) $(EXPREC_ARCH) -O3 --fmad=false -prec-div=true -ftz=false -Xptxas -Werror -Werror all-warnings -shared -Xcompiler -fPIC,-Wall,-Wextra,-Werror $< -o $@

# EXPREC_SIM_SO (formhp-exprec-1029): the same chain on the host, lane for lane (CPU tests; the boot self-test's bit reference)
EXPREC_SIM_SO ?= libformhp_exprec_sim.so
$(EXPREC_SIM_SO): formhp_exprec_sim.cpp formhp_exprec_math.cuh formhp_exprec_args.h
	$(CXX) $(STD) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math -fPIC -shared $< -o $@

# KVS_SO (formhp-kvstream-1102): the KV streaming kernels (resolve / copy / append / reset) over pinned host memory, adopted from Basalt kv_stream.cu (MIT).
# sm_86 + sm_120; the Python loader (layers/moe/formhp_kvstream.py) builds into a writable cache dir the same way as the ZC library:
#   make -C <this dir> KVS_SO=/cache/libformhp_kvstream.so /cache/libformhp_kvstream.so
KVS_SO ?= libformhp_kvstream.so
$(KVS_SO): formhp_kvstream.cu formhp_kvstream_kernels.cuh formhp_kvstream_many.cuh
	$(NVCC) $(STD) $(ARCH) -O2 -Xptxas -Werror -Werror all-warnings -shared -Xcompiler -fPIC,-Wall,-Wextra,-Werror $< -o $@

# KVS_SIM_SO (formhp-kvstream-1102): the SAME kernel source over the host simulation of the CUDA primitives (formhp_host_sim.h): CPU tests only
KVS_SIM_SO ?= libformhp_kvstream_sim.so
$(KVS_SIM_SO): formhp_kvstream_sim.cpp formhp_kvstream_kernels.cuh formhp_kvstream_many.cuh formhp_host_sim.h formhp_door_common.h ../formhp_door_protocol.h
	$(CXX) $(STD) -O1 -g -Wall -Wextra -Werror -Wno-unknown-pragmas -pthread -fPIC -shared $< -o $@

# V100MOE_SO (formhp-v100-launches-1107): the V100 expert pass with ONE kernel start per stage over all groups (1Cat-vLLM raw NVFP4 kernel bodies,
# Apache-2.0, grid-stride over the occupied groups). sm_70 only; formhp_v100_launch.py builds the same command into ~/.cache/flliper_v100:
#   make -C <this dir> NVCC=/usr/local/cuda-12.8/bin/nvcc V100MOE_SO=/cache/libformhp_v100_moe_launch.so /cache/libformhp_v100_moe_launch.so
V100MOE_SO ?= libformhp_v100_moe_launch.so
V100MOE_ARCH ?= -gencode arch=compute_70,code=sm_70 -Wno-deprecated-gpu-targets
$(V100MOE_SO): formhp_v100_moe_launch.cu
	$(NVCC) $(STD) $(V100MOE_ARCH) -O2 -Xptxas -Werror -Werror all-warnings -shared -Xcompiler -fPIC $< -o $@

# V100G_SO (formhp-v100grouped-1110, K1a): the GROUPED NVFP4 decode kernels (plan / W13 / W2 / reduce: weights read once per pack of up to 8 lookups; 1Cat-vLLM
# nvfp4_grouped_decode_sm70.cu bodies, Apache-2.0, with raw e4m3 scales, expert-level plan for 2560 lookups, grid-stride packs). sm_70 only;
# formhp_v100_launch.build_grouped() builds the same command into ~/.cache/flliper_v100:
#   make -C <this dir> NVCC=/usr/local/cuda-12.8/bin/nvcc V100G_SO=/cache/libformhp_v100_grouped.so /cache/libformhp_v100_grouped.so
V100G_SO ?= libformhp_v100_grouped.so
$(V100G_SO): formhp_v100_grouped.cu formhp_v100_grouped_kernels.cuh
	$(NVCC) $(STD) $(V100MOE_ARCH) -O2 -Xptxas -Werror -Werror all-warnings -shared -Xcompiler -fPIC $< -o $@

# V100G_SIM_SO (formhp-v100grouped-1110, K1a): the SAME kernel source over the host simulation (formhp_host_sim.h + fp16 + mma m8n8k4 as a warp exchange):
# CPU tests only. SIM_DEFS carries the mutants (-DFORMHP_V100G_MUT=n).
V100G_SIM_SO ?= libformhp_v100_grouped_sim.so
$(V100G_SIM_SO): formhp_v100_grouped_sim.cpp formhp_v100_grouped_kernels.cuh formhp_host_sim.h formhp_door_common.h ../formhp_door_protocol.h
	$(CXX) $(STD) -O1 -g -Wall -Wextra -Werror -Wno-unknown-pragmas -pthread -fPIC -shared $(SIM_DEFS) $< -o $@

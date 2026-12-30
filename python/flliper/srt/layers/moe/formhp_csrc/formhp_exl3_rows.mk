# formhp_exl3_rows: products of 6 to 12 rows with packed EXL3 matrices, after ExLlamaV3 (models/deepseek_v41_exl3_rows.py builds through this into a writable cache dir):
#   make -C <this dir> -f formhp_exl3_rows.mk XR_SO=/cache/libformhp_exl3_rows.so /cache/libformhp_exl3_rows.so
#   make -C <this dir> -f formhp_exl3_rows.mk XR_SIM_SO=/cache/libformhp_exl3_rows_sim.so /cache/libformhp_exl3_rows_sim.so
NVCC ?= /usr/local/cuda/bin/nvcc
CXX  ?= g++
ARCH ?= -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120
STD  := -std=c++17
# a test names what ptxas says of the kernels: XR_EXTRA="-Xptxas -v"
XR_EXTRA ?=
XR_SO ?= libformhp_exl3_rows.so
XR_SIM_SO ?= libformhp_exl3_rows_sim.so

all: $(XR_SO) $(XR_SIM_SO)

$(XR_SO): formhp_exl3_rows.cu formhp_exl3_rows.cuh
	$(NVCC) $(STD) $(ARCH) -O3 -Xptxas -Werror -Werror all-warnings -Xcompiler -Wall,-Wextra,-Werror $(XR_EXTRA) -shared -Xcompiler -fPIC $< -o $@

$(XR_SIM_SO): formhp_exl3_rows_sim.cpp formhp_exl3_rows.cuh formhp_host_sim.h
	$(CXX) $(STD) -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-strict-aliasing -fno-strict-aliasing -pthread -fPIC -shared $< -o $@

clean:
	rm -f libformhp_exl3_rows.so libformhp_exl3_rows_sim.so

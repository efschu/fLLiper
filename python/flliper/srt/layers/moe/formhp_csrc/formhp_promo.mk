# SPDX-License-Identifier: Apache-2.0
# nemochonk-1221 (k46f): Basalt's promotion rule for every layer in one call (formhp_promo.pick, native; bit for bit the numpy form).
# Its own makefile: the swap engine's libraries hash the main Makefile, a target here does not rebuild them.
CXX ?= g++
STD := -std=c++17
PROMO_SO ?= libformhp_promo.so
$(PROMO_SO): formhp_promo_pick.cpp formhp_xchg_plan.cpp
	$(CXX) $(STD) -O3 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fPIC -shared $^ -o $@

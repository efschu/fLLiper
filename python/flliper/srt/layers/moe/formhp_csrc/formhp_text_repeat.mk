# SPDX-License-Identifier: Apache-2.0
# What followed the last time the end of a text stood in it (speculative/formhp_text_repeat). Its own makefile: a target here rebuilds nobody else's library.
CXX ?= g++
STD := -std=c++17
REPEAT_SO ?= libformhp_text_repeat.so
$(REPEAT_SO): formhp_text_repeat.cpp
	$(CXX) $(STD) -O2 -Wall -Wextra -Werror -fPIC -shared $< -o $@

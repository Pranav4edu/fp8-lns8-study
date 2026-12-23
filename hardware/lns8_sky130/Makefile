SIM ?= icarus
TOPLEVEL_LANG = verilog
VERILOG_SOURCES = $(wildcard $(CURDIR)/rtl/*.sv)
COCOTB_TOPLEVEL = lns8_alu
COCOTB_TEST_MODULES = cocotb_lns8
COMPILE_ARGS += -g2012
export PYTHONPATH := $(CURDIR):$(CURDIR)/tests:$(PYTHONPATH)
include $(shell cocotb-config --makefiles)/Makefile.sim

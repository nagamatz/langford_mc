# Makefile for building the Langford reports (.tex -> .pdf)
#
# Usage:
#   make              # build all PDFs from .tex sources
#   make <name>.pdf   # build a specific PDF (e.g. make langford_mc.pdf)
#   make clean        # remove auxiliary files
#   make distclean    # also remove generated PDFs

LATEXMK     ?= latexmk
LATEXENGINE ?= -lualatex

# Let \includegraphics find figures stored in ../figures (trailing : keeps defaults)
export TEXINPUTS := .:../figures:$(TEXINPUTS)

TEX_SOURCES := $(wildcard *.tex)
PDF_TARGETS := $(TEX_SOURCES:.tex=.pdf)

.PHONY: all clean distclean
.SUFFIXES:

all: $(PDF_TARGETS)

%.pdf: %.tex
	$(LATEXMK) $(LATEXENGINE) -interaction=nonstopmode -halt-on-error -file-line-error $<

clean:
	$(LATEXMK) -c
	rm -f *.aux *.log *.out *.toc *.fls *.fdb_latexmk *.synctex.gz *.nav *.snm *.vrb *.pdf

distclean: clean
	rm -f $(PDF_TARGETS)

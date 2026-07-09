#!/usr/bin/env Rscript
# Normalization (scrapper-backed) for omnibenchmark.
#
# Normalizes scRNA-seq data using scrapper::normalizeRnaCounts.se() on a
# cell-subsetted H5AD object

suppressPackageStartupMessages({
  library(HDF5Array)
  library(scrapper)
  library(SingleCellExperiment)
  library(anndataR)
})

# arg parsing
source("src/common/cli.R")
p <- arg_parser("NORM module")
p <- add_base_args(p)                      # --output_dir, --name
p <- add_stage_args(p, "NORM")  # the stage I/O contract
# your own method params — argparser directly (its add_argument requires `help`):
#p <- add_argument(p, "--param", type = "integer", help = "number of PCs")
p <- add_argument(p, "--flavor", type = "character", help = "normalisation flavor")
#p <- add_argument(p, "--alpha", type = "integer", help = "overdispersion")
args <- parse_args(p)                      # argparser's own parser

# BSD 2-Clause License

# Copyright (c) 2022, Pachter Lab
# All rights reserved.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# CLR (Centered Log-Ratio): PFlog / shifted CLR. The shift is
# the variance-stabilizing pseudocount y0 = 1/(4*alpha), applied on the count
# scale as log(x + y0), then centered within each cell. This matches the scclr
# sparse implementation center(log1p(4*alpha*x)) up to a per-cell-removed
# constant. It is intentionally not the older size-factor formula
# log(x / sf + y0).
clr_fnc <- function(UMI, alpha){
  if(inherits(UMI, "sparseMatrix")){
    UMI <- as.matrix(UMI)
  }
  logpf <- log(UMI + 1 / (4 * alpha))
  sweep(logpf, MARGIN = 2, STATS = MatrixGenerics::colMeans2(logpf), FUN = "-")
}


# logging
cat(sprintf("Full command: %s\n", paste(commandArgs(trailingOnly = FALSE), collapse = " ")))
cat(sprintf("LOG: command line args\n----------------------------------\n"))
for (i in 1:length(args))
  cat(sprintf("  %s: %s\n", names(args)[i], args[[i]]))
cat(sprintf("----------------------------------\n"))

# TODO: throw error when args are not right

dir.create(args$output_dir, showWarnings = FALSE, recursive = TRUE)

# read cellids to subset on
cellids <- readLines(gzfile(args$filtered_cellids))
cat("length(cellids):", length(cellids), "\n")

# read H5AD into SCE
sce <- read_h5ad(args$rawdata_h5ad, as = "SingleCellExperiment")
sce <- sce[,cellids]
#sce <- normalizeRnaCounts.se(sce)
#d <- Matrix(logcounts(sce), sparse = TRUE)

# only really valid for 4.5.x
cnts <- Matrix(counts(sce), sparse = TRUE)

d <- clr_fnc(cnts, alpha = 0.05) #args$alpha)

output_file <- file.path(args$output_dir, paste0(args$name, "_normalized.h5"))
writeTENxMatrix(d, output_file, group="matrix")
cat(sprintf("wrote: %s\n", output_file))
file.info(output_file)[,c("size", "ctime")]
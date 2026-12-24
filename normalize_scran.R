#!/usr/bin/env Rscript
# Normalization (scran deconvolution) for omnibenchmark.
#
# Computes per-cell pooling/deconvolution size factors with scran::quickCluster()
# and scran::computeSumFactors(), centers them with scrapper::centerSizeFactors(),
# writes the log-normalized matrix (TENx CSC H5), and saves the centered size
# factors as a sidecar TSV right next to normalized_h5 for Q1 factor-ratio checks.

suppressPackageStartupMessages({
  library(HDF5Array)
  library(scran)
  library(scrapper)
  library(SingleCellExperiment)
  library(anndataR)
  library(obkit)
})

source("src/read_counts.R")

args <- cli_schema("src/common/schema/NORM.json") |>
  cli_params(
    backend = cli_param("character", choices = c("memory", "delayed"))
  ) |>
  cli_outputs("normalized_h5") |>
  cli_parse()

print_cmdline()
print_args(args)

# Read kept cell and feature IDs from FILT
cellids <- readLines(gzfile(args$filtered_cellids))
print_message(sprintf("length(cellids) = %d", length(cellids)))

featureids <- readLines(gzfile(args$filtered_featureids))
print_message(sprintf("length(featureids) = %d", length(featureids)))

# Load raw counts and subset to filtered features x cells
sce <- read_counts(args$rawdata_h5ad, args$backend)
sce <- sce[featureids, cellids]
cnts <- counts(sce)

# scran preclustering + deconvolution size factors (seeded for reproducibility)
set.seed(42L)
clusters <- if (ncol(sce) >= 100L) quickCluster(sce) else NULL
if (!is.null(clusters)) {
  print_message(sprintf("quickCluster produced %d clusters", nlevels(clusters)))
} else {
  print_message(sprintf("ncol(sce) = %d < 100; running computeSumFactors without preclustering", ncol(sce)))
}

sce <- computeSumFactors(sce, clusters = clusters, positive = TRUE)
sf_scran <- centerSizeFactors(sizeFactors(sce))

if (any(!is.finite(sf_scran) | sf_scran <= 0)) {
  stop("scran size factors must be finite and strictly positive")
}
print_message(sprintf("scran size factor range: [%g, %g]", min(sf_scran), max(sf_scran)))

# Normalize using the same scrapper function as nr_scrapper
d <- normalizeCounts(cnts, sf_scran)

output_file <- args$outputs[["normalized_h5"]]
writeTENxMatrix(d, output_file, group = "matrix", level = 0)
print_message(sprintf("wrote: %s", output_file))

# Save scran size factors as a sidecar TSV matching FILT's format
sf_file <- sub("_normalized\\.h5$", "_size_factors.tsv", output_file)
if (sf_file == output_file) {
  sf_file <- paste0(output_file, ".size_factors.tsv")
}
write.table(
  data.frame(
    cell_id = colnames(sce),
    size_factor = as.numeric(sf_scran),
    stringsAsFactors = FALSE
  ),
  file = sf_file,
  sep = "\t",
  quote = FALSE,
  row.names = FALSE
)
print_message(sprintf("wrote: %s", sf_file))

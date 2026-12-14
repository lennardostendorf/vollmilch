# Builds a SpatialExperiment from the files written by `vollmilch to_spe` (this folder).
#   Rscript make_spe.R [folder]   ->  folder/__RDS__ (date of the export)
# assays: counts = raw per-cell intensities, asinh = asinh(intensity / cofactor) as used by vollmilch
# (the main measure); per further measure (measures.also) <measure> and <measure>_asinh, e.g.
# nucleus_mean, nucleus_mean_asinh (pos: no asinh);
# rowData = marker, compartment, stat, cofactor; colData = sample (sample_id), position, morphology,
# Leiden clusters, gated populations; reducedDims = UMAPs (NA for cells outside a subsampled embedding);
# spatialCoords = x_um, y_um as in the image (y downwards, like QuPath). No images: the source image
# of every sample is listed in metadata(spe)$vollmilch$images.
suppressPackageStartupMessages({
  library(SpatialExperiment)
  library(Matrix)
})
args <- commandArgs(trailingOnly = TRUE)
dir <- if (length(args)) args[1] else "."
f <- function(x) file.path(dir, x)

markers <- read.csv(f("markers.csv.gz"), check.names = FALSE)
cells <- readLines(gzfile(f("barcodes.tsv.gz")))
mat <- function(file) {
  m <- as(readMM(gzfile(f(file))), "CsparseMatrix")
  dimnames(m) <- list(markers$marker, cells)
  m
}

meta <- read.csv(f("metadata.csv.gz"), row.names = 1, check.names = FALSE)[cells, , drop = FALSE]
for (col in grep("^(leiden_|population)", names(meta), value = TRUE)) meta[[col]] <- factor(meta[[col]])
meta$sample_id <- as.character(meta$sample)
coords <- as.matrix(meta[, c("x_um", "y_um")])
meta <- meta[, setdiff(names(meta), c("x_um", "y_um")), drop = FALSE]

dims <- list()
for (file in list.files(dir, pattern = "^reduction_umap.*\\.csv\\.gz$")) {
  name <- sub("^reduction_(.*)\\.csv\\.gz$", "\\1", file)
  emb <- as.matrix(read.csv(f(file), row.names = 1))[cells, , drop = FALSE]
  colnames(emb) <- paste0("UMAP", seq_len(ncol(emb)))
  dims[[name]] <- emb
}

rd <- S4Vectors::DataFrame(markers[, setdiff(names(markers), "marker"), drop = FALSE], row.names = markers$marker)
assays <- list(counts = mat("matrix.mtx.gz"), asinh = mat("asinh.mtx.gz"))
ms <- if (file.exists(f("measures.csv.gz"))) read.csv(f("measures.csv.gz"), stringsAsFactors = FALSE) else NULL
for (i in which(!as.logical(ms$main))) {
  assays[[ms$measure[i]]] <- mat(ms$counts[i])
  if (!is.na(ms$asinh[i]) && nzchar(ms$asinh[i])) assays[[paste0(ms$measure[i], "_asinh")]] <- mat(ms$asinh[i])
}
spe <- SpatialExperiment(
  assays = assays,
  rowData = rd,
  colData = S4Vectors::DataFrame(meta, check.names = FALSE),
  spatialCoords = coords,
  reducedDims = dims
)

leiden <- grep("^leiden_", names(meta), value = TRUE)
labels <- if ("population" %in% names(meta)) "population" else if (length(leiden)) tail(leiden, 1) else NULL
if (!is.null(labels)) colLabels(spe) <- meta[[labels]]

S4Vectors::metadata(spe)$vollmilch <- list(
  version = "__VERSION__",
  compartment = markers$compartment[1], stat = markers$stat[1],
  measures = ms,
  labels = labels,
  images = if (file.exists(f("images.csv.gz"))) read.csv(f("images.csv.gz")) else NULL
)

saveRDS(spe, f("__RDS__"))
cat(sprintf("__RDS__: %d cells x %d markers; %d samples; reducedDims: %s; labels: %s\n",
            ncol(spe), nrow(spe), length(unique(spe$sample_id)),
            paste(reducedDimNames(spe), collapse = ", "), if (is.null(labels)) "none" else labels))

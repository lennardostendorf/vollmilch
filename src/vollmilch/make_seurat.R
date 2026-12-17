# Builds a Seurat object from the files written by `vollmilch to_seurat` (this folder).
#   Rscript make_seurat.R [folder]   ->  folder/__RDS__ (date of the export)
# assay __ASSAY__ = the main measure: counts = raw per-cell intensities, data = asinh(intensity / cofactor)
# as used by vollmilch; one more assay per further measure (measures.also, e.g. nucleus_mean,
# cell_median) with the same layers (pos: data = the share of pixels > 0 itself);
# metadata = sample, position, morphology, Leiden clusters, gated populations;
# obj@misc$cofactors = markers.csv.gz: feature, marker, compartment, stat, cofactor (row names = feature);
# reductions = UMAPs (NA for cells outside a subsampled embedding) and "spatial": x and -y in um,
# so DimPlot(obj, reduction = "spatial") shows the tissue as in the image (metadata y_um is unflipped).
suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
})
args <- commandArgs(trailingOnly = TRUE)
dir <- if (length(args)) args[1] else "."
f <- function(x) file.path(dir, x)

counts <- Read10X(dir, gene.column = 1)
asinh_data <- as(readMM(gzfile(f("asinh.mtx.gz"))), "CsparseMatrix")
dimnames(asinh_data) <- dimnames(counts)

meta <- read.csv(f("metadata.csv.gz"), row.names = 1, check.names = FALSE)
for (col in grep("^(leiden_|population)", names(meta), value = TRUE)) meta[[col]] <- factor(meta[[col]])

obj <- CreateSeuratObject(counts = counts, assay = "__ASSAY__", meta.data = meta[colnames(counts), , drop = FALSE])
obj <- SetAssayData(obj, layer = "data", new.data = asinh_data)
obj$orig.ident <- factor(obj$sample)  # Seurat would cut the cell names at "_" instead

# further measures: one assay each, same markers and cells
read_mat <- function(file) {
  m <- as(readMM(gzfile(f(file))), "CsparseMatrix")
  dimnames(m) <- dimnames(counts)
  m
}
if (file.exists(f("measures.csv.gz"))) {
  ms <- read.csv(f("measures.csv.gz"), stringsAsFactors = FALSE)
  for (i in which(!as.logical(ms$main))) {
    m <- read_mat(ms$counts[i])
    a <- if (!is.na(ms$asinh[i]) && nzchar(ms$asinh[i])) read_mat(ms$asinh[i]) else m
    assay <- CreateAssay5Object(counts = m, data = a)
    Key(assay) <- paste0(gsub("[^A-Za-z0-9]", "", ms$measure[i]), "_")
    obj[[ms$measure[i]]] <- assay
  }
}
DefaultAssay(obj) <- "__ASSAY__"

# asinh cofactor per marker (used for the data layer of every assay)
cofactors <- read.csv(f("markers.csv.gz"), check.names = FALSE, stringsAsFactors = FALSE)
rownames(cofactors) <- cofactors$feature
obj@misc$cofactors <- cofactors  # not Misc<-, which drops the data.frame class

for (file in list.files(dir, pattern = "^reduction_.*\\.csv\\.gz$")) {
  name <- sub("^reduction_(.*)\\.csv\\.gz$", "\\1", file)
  emb <- as.matrix(read.csv(f(file), row.names = 1))[colnames(obj), , drop = FALSE]
  key <- paste0(gsub("[^A-Za-z0-9]", "", name), "_")
  colnames(emb) <- paste0(key, seq_len(ncol(emb)))
  obj[[name]] <- CreateDimReducObject(embeddings = emb, key = key, assay = "__ASSAY__")
}

if ("population" %in% names(obj[[]])) {
  Idents(obj) <- "population"
} else {
  leiden <- grep("^leiden_", names(obj[[]]), value = TRUE)
  Idents(obj) <- if (length(leiden)) tail(leiden, 1) else "orig.ident"
}

saveRDS(obj, f("__RDS__"))
cat(sprintf("__RDS__: %d cells x %d markers; assays: %s; reductions: %s; identities: %s\n",
            ncol(obj), nrow(obj), paste(Assays(obj), collapse = ", "), paste(Reductions(obj), collapse = ", "),
            paste(head(levels(Idents(obj)), 8), collapse = ", ")))

from __future__ import annotations
import anndata as ad
import scanpy as sc
import pandas as pd
import matplotlib.pyplot as plt
import scanpy.external as sce
import seaborn as sns
import numpy as np
import os
import scvi

adata= sc.read_h5ad ('/lustre/scratch125/cellgen/vento/ms86/Liver_atlas/output/June/CellBender/Only_LEAP/SCVI3000_cellbender_Annotations.h5ad')

import celltypist
from pathlib import Path

# Output folder
MODEL_DIR = Path("/lustre/scratch125/cellgen/vento/ms86/Liver_atlas/output/CellTypist_models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Create a training object from raw counts
adata_train = adata.raw.to_adata()

# Select 3000 HVGs using raw counts
sc.pp.highly_variable_genes(
    adata_train,
    n_top_genes=3000,
    flavor="seurat_v3"
)

# Normalize all genes to 10,000 counts per cell
sc.pp.normalize_total(
    adata_train,
    target_sum=1e4
)

# Log transform
sc.pp.log1p(adata_train)

# Keep only the selected HVGs
adata_train = adata_train[
    :,
    adata_train.var["highly_variable"]
].copy()

print(adata_train)
print(f"Number of HVGs: {adata_train.n_vars}")

# Train CellTypist
model = celltypist.train(
    adata_train,
    labels="cell_type",  # change this to your annotation column
    feature_selection=False,
    n_jobs=16,
    check_expression=False
)

# Save model
model.write(
    MODEL_DIR / "RefAtlas_3000HVG.pkl"
)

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

pd.options.future.infer_string = False

# ── Load ──────────────────────────────────────────────────
adata = sc.read_h5ad("/lustre/scratch125/cellgen/vento/ms86/Liver_atlas/output/June/CellBender/Only_LEAP/adata_inner_processed.h5ad")

# ── HVG parameters ───────────────────────────────────────────
N_HVG            = 3000
HVG_FLAVOR       = "seurat_v3"
HVGs_BATCH_COL   = None      

# ── scVI covariate columns ────────────────────────────────────
DATASET_COL      = "study"
DONOR_COL        = "donor_id"
CELL_CYCLE_PHASE = "phase"

# ── scVI parameters ───────────────────────────────────────────
N_LATENT        = 60
N_LAYERS        = 1
GENE_LIKELIHOOD = "nb"
MAX_EPOCHS      = 400
EARLY_STOPPING  = True
DISPERSION      = "gene"

scvi.settings.seed = 0

# ── HVGs: only used for training, NOT for final saved object ──
sc.pp.highly_variable_genes(
    adata,
    n_top_genes = N_HVG,
    layer       = "counts",
    flavor      = HVG_FLAVOR,
    batch_key   = HVGs_BATCH_COL,
)
sc.pl.highly_variable_genes(adata)

bdata = adata[:, adata.var["highly_variable"]].copy()

# ── sanity checks ───────────────────────────────────────────
for col in [DONOR_COL, DATASET_COL, CELL_CYCLE_PHASE]:
    if col not in bdata.obs.columns:
        raise ValueError(f"Column '{col}' not found. Available: {bdata.obs.columns.tolist()}")

print(f"Number of donors: {bdata.obs[DONOR_COL].nunique()}")
print(f"Number of datasets: {bdata.obs[DATASET_COL].nunique()}")
print(f"Phase categories: {bdata.obs[CELL_CYCLE_PHASE].value_counts()}")

print(f"Full adata genes: {adata.n_vars}")
print(f"Training HVGs:    {bdata.n_vars}")

# ── scVI setup ───────────────────────────────────────────────
scvi.model.SCVI.setup_anndata(
    bdata,
    layer                       = "counts",
    batch_key                   = DATASET_COL,
    categorical_covariate_keys  = [DONOR_COL, CELL_CYCLE_PHASE],
)

model = scvi.model.SCVI(
    bdata,
    n_layers        = N_LAYERS,
    n_latent        = N_LATENT,
    gene_likelihood = GENE_LIKELIHOOD,
    dispersion      = DISPERSION,
)

model.train(
    max_epochs             = MAX_EPOCHS,
    early_stopping          = EARLY_STOPPING,
    early_stopping_patience = 30,
)

# ── UMAP ──────────────────────────────────────────────────
# Get latent representation from HVG-trained model
# but store it in the FULL adata object
adata.obsm["X_scVI_inner"] = model.get_latent_representation()

sc.pp.neighbors(adata, use_rep="X_scVI_inner", n_neighbors=30)
sc.tl.umap(adata)

# ── Save ──────────────────────────────────────────────────
model.save("/lustre/scratch125/cellgen/vento/ms86/Liver_atlas/output/June/CellBender/Only_LEAP/SCVI3000_cellbender_inner", overwrite=True)

# Save FULL adata with all genes
adata.write_h5ad("/lustre/scratch125/cellgen/vento/ms86/Liver_atlas/output/June/CellBender/Only_LEAP/SCVI3000_cellbender_inner.h5ad")

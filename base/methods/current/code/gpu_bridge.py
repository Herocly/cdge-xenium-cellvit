"""Bridge old AnnData/Scanpy stages to a separate RAPIDS Python process."""
from __future__ import annotations

import os
import subprocess
import tempfile
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


def run_gpu(adata: ad.AnnData, mode: str) -> list[str]:
    gpu_python = os.environ["CDGE_GPU_PYTHON"]
    worker = Path(__file__).with_name("gpu_stage_worker.py")
    matrix = adata.obsm["X_cnv"] if mode == "post_cnv" else adata.X
    with tempfile.TemporaryDirectory(prefix=f"cdge_{mode}_") as temporary:
        folder = Path(temporary)
        ad.AnnData(X=sparse.csr_matrix(matrix)).write_h5ad(folder / "input.h5ad")
        subprocess.run([gpu_python, str(worker), "--mode", mode,
                        "--input", str(folder / "input.h5ad"),
                        "--output", str(folder / "result")], check=True)
        result = folder / "result"
        pca = np.load(result / "pca.npy")
        adata.obsm["X_cnv_pca" if mode == "post_cnv" else "X_pca"] = pca
        if mode != "post_cnv" and (result / "loadings.npy").exists():
            adata.varm["PCs"] = np.load(result / "loadings.npy")
        if mode != "post_cnv" and (result / "pca_info.npz").exists():
            with np.load(result / "pca_info.npz") as info:
                adata.uns["pca"] = {key: info[key] for key in info.files}
        graph_name = "cnv_neighbors" if mode == "post_cnv" else "neighbors"
        for kind in ("connectivities", "distances"):
            key = f"{graph_name}_{kind}" if mode == "post_cnv" else kind
            adata.obsp[key] = sparse.load_npz(result / f"{kind}.npz")
        adata.uns[graph_name] = {
            "connectivities_key": "cnv_neighbors_connectivities" if mode == "post_cnv" else "connectivities",
            "distances_key": "cnv_neighbors_distances" if mode == "post_cnv" else "distances",
            "params": {"n_neighbors": 15, "method": "rapids", "metric": "euclidean",
                       "use_rep": "X_cnv_pca" if mode == "post_cnv" else "X_pca", "random_state": 0},
        }
        keys = ["leiden_res_2.00"] if mode == "expression" else (
            [f"cnv_leiden_res{r}" for r in (0.1, 0.2, 0.3)] if mode == "post_cnv" else [])
        for key in keys:
            labels = np.load(result / f"{key}.npy", allow_pickle=False).astype(str)
            if labels.size != adata.n_obs:
                raise ValueError(f"GPU labels have {labels.size} cells, expected {adata.n_obs}")
            adata.obs[key] = pd.Categorical(labels)
        if mode == "post_cnv":
            from matplotlib import colormaps
            from matplotlib.colors import to_hex
            for key in keys:
                categories = adata.obs[key].cat.categories
                palette = colormaps["tab20"].resampled(max(len(categories), 1))
                adata.uns[f"{key}_colors"] = [to_hex(palette(i)) for i in range(len(categories))]
                try:
                    sc.tl.dendrogram(adata, groupby=key)
                except Exception as exc:
                    warnings.warn(f"Could not compute dendrogram for {key}: {exc}", RuntimeWarning)
            adata.uns.setdefault("insitucnv", {})["cluster_keys"] = keys
        adata.uns.setdefault("gpu_experiment", {})[mode] = "RAPIDS via separate Python process"
        return keys

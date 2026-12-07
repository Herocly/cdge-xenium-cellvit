#!/usr/bin/env python3
"""Create the cell-count input expected by this pipeline from HEST transcripts.

This keeps the teacher's cell/gene aggregation and 10-gene/20-cell filters.
Clustering is left to the pipeline's label-free molecular preparation stage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import sparse


def prepare(transcripts: Path, segmentation: Path, output: Path, minimum_match: float) -> dict:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to replace existing input: {output}")
    if not transcripts.is_file() or not segmentation.is_file():
        raise FileNotFoundError("HEST transcripts and Xenium nucleus segmentation are required")
    # The teacher groups each transcript by cell_id and feature_name. Read only
    # these columns so aligned transcript coordinates do not fill memory.
    frame = pd.read_parquet(transcripts, columns=["cell_id", "feature_name"])
    frame = frame.loc[~frame["cell_id"].isin([-1, "-1"])].copy()
    frame["cell_id"] = frame["cell_id"].map(lambda x: x.decode() if isinstance(x, bytes) else str(x))
    frame["feature_name"] = frame["feature_name"].map(lambda x: x.decode() if isinstance(x, bytes) else str(x))
    frame = frame.loc[frame["cell_id"].ne("") & frame["feature_name"].ne("")]
    grouped = frame.groupby(["cell_id", "feature_name"], sort=True).size()
    if grouped.empty:
        raise ValueError("No assigned cell transcripts")
    cells = pd.Index(grouped.index.get_level_values(0).unique(), name="cell_id")
    genes = pd.Index(grouped.index.get_level_values(1).unique(), name="feature_name")
    rows = cells.get_indexer(grouped.index.get_level_values(0))
    cols = genes.get_indexer(grouped.index.get_level_values(1))
    counts = sparse.coo_matrix((grouped.to_numpy(dtype=np.int64), (rows, cols)),
                               shape=(len(cells), len(genes))).tocsr()
    # Equivalent to the teacher's filter_cells(min_genes=10), then
    # filter_genes(min_cells=20). Preserve the original integer counts.
    keep_cells = np.diff(counts.indptr) >= 10
    counts = counts[keep_cells]
    cells = cells[keep_cells]
    keep_genes = np.asarray((counts > 0).sum(axis=0)).ravel() >= 20
    counts = counts[:, keep_genes].tocsr()
    genes = genes[keep_genes]
    if not len(cells) or not len(genes):
        raise ValueError("No cells or genes remain after the teacher's filters")
    nuclei = gpd.read_parquet(segmentation)
    nucleus_ids = set(nuclei.index.map(str))
    matched = int(cells.isin(nucleus_ids).sum())
    fraction = matched / len(cells)
    if fraction < minimum_match:
        raise ValueError(f"Only {matched}/{len(cells)} cell IDs match nuclei; check sample identity")
    data = ad.AnnData(X=counts, obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=genes))
    data.layers["counts"] = counts.copy()
    output.parent.mkdir(parents=True, exist_ok=True)
    data.write_h5ad(output)
    return {"output": str(output), "cells": len(cells), "genes": len(genes),
            "matched_nuclei": matched, "match_fraction": fraction,
            "transcripts": str(transcripts.resolve()), "segmentation": str(segmentation.resolve())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hest-dir", type=Path, required=True)
    parser.add_argument("--sample-id", nargs="+", required=True,
                        help="One or more HEST sample IDs")
    parser.add_argument("--minimum-match", type=float, default=0.9)
    args = parser.parse_args()
    for sid in args.sample_id:
        if not sid.replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"Unsafe sample ID: {sid}")
    if len(set(args.sample_id)) != len(args.sample_id):
        raise ValueError("Duplicate sample IDs")
    root = args.hest_dir
    for sid in args.sample_id:
        result = prepare(root / "transcripts" / f"{sid}_transcripts.parquet",
                         root / "xenium_seg" / f"{sid}_xenium_nucleus_seg.parquet",
                         root / "proc_adata" / f"{sid}.h5ad", args.minimum_match)
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

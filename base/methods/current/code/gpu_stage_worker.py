"""Isolated RAPIDS worker for the TENX94 GPU timing experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import anndata as ad
import cupy as cp
import numpy as np
import rapids_singlecell as rsc
from scipy import sparse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("expression", "pre_cnv", "post_cnv"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    data = ad.read_h5ad(args.input)
    data.X = sparse.csr_matrix(data.X).astype(np.float32)
    read_seconds = perf_counter() - started
    started = perf_counter()
    rsc.get.anndata_to_GPU(data)
    cp.cuda.Stream.null.synchronize()
    transfer_seconds = perf_counter() - started
    n_pcs = 30 if args.mode == "expression" else 50
    started = perf_counter()
    rsc.pp.pca(data, n_comps=n_pcs, zero_center=args.mode != "post_cnv", rng=0)
    cp.cuda.Stream.null.synchronize()
    pca_seconds = perf_counter() - started
    key = "cnv_neighbors" if args.mode == "post_cnv" else "neighbors"
    started = perf_counter()
    rsc.pp.neighbors(data, n_neighbors=15, n_pcs=n_pcs, key_added=key, rng=0)
    cp.cuda.Stream.null.synchronize()
    neighbors_seconds = perf_counter() - started
    clusters = {}
    if args.mode == "expression":
        started = perf_counter()
        rsc.tl.leiden(data, resolution=2.0, neighbors_key=key,
                      key_added="leiden_res_2.00", rng=0)
        cp.cuda.Stream.null.synchronize()
        clusters["leiden_res_2.00"] = perf_counter() - started
    elif args.mode == "post_cnv":
        for resolution in (0.1, 0.2, 0.3):
            cluster_key = f"cnv_leiden_res{resolution}"
            started = perf_counter()
            rsc.tl.leiden(data, resolution=resolution, neighbors_key=key,
                          key_added=cluster_key, rng=0)
            cp.cuda.Stream.null.synchronize()
            clusters[cluster_key] = perf_counter() - started
    args.output.mkdir(parents=True, exist_ok=True)
    pca = data.obsm["X_pca"]
    np.save(args.output / "pca.npy", cp.asnumpy(pca) if isinstance(pca, cp.ndarray) else np.asarray(pca))
    if "PCs" in data.varm:
        loading = data.varm["PCs"]
        np.save(args.output / "loadings.npy", cp.asnumpy(loading) if isinstance(loading, cp.ndarray) else np.asarray(loading))
    if "pca" in data.uns:
        pca_info = data.uns["pca"]
        np.savez(args.output / "pca_info.npz", **{k: np.asarray(v) for k, v in pca_info.items() if k in ("variance", "variance_ratio")})
    graph_name = "cnv_neighbors" if args.mode == "post_cnv" else "neighbors"
    for kind in ("connectivities", "distances"):
        source_key = f"{graph_name}_{kind}" if args.mode == "post_cnv" else f"neighbors_{kind}"
        if source_key not in data.obsp:
            source_key = kind
        sparse.save_npz(args.output / f"{kind}.npz", sparse.csr_matrix(data.obsp[source_key]))
    for cluster_key in clusters:
        np.save(args.output / f"{cluster_key}.npy", data.obs[cluster_key].astype(str).to_numpy(dtype="U64"))
    report = {"mode": args.mode, "cells": data.n_obs, "genes": data.n_vars,
              "read_s": round(read_seconds, 3), "transfer_s": round(transfer_seconds, 3),
              "pca_s": round(pca_seconds, 3), "neighbors_s": round(neighbors_seconds, 3),
              "leiden_s": {k: round(v, 3) for k, v in clusters.items()},
              "graph_edges": int(data.obsp[source_key].nnz)}
    (args.output / "gpu_timing.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

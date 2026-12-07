#!/usr/bin/env python3
"""Extract H&E patch coordinates using the teacher's TRIDENT settings."""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hest-dir", type=Path, required=True)
    parser.add_argument("--sample-id", nargs="+", required=True,
                        help="One or more HEST sample IDs")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--mag", type=int, default=40)
    parser.add_argument("--patch-size", type=int, default=256)
    args = parser.parse_args()
    for sid in args.sample_id:
        if not sid.replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"Unsafe sample ID: {sid}")
    if len(set(args.sample_id)) != len(args.sample_id):
        raise ValueError("Duplicate sample IDs")

    from trident import load_wsi
    from trident.segmentation_models import segmentation_model_factory

    model = segmentation_model_factory(model_name="hest", confidence_thresh=0.5)
    for sid in args.sample_id:
        wsi = args.hest_dir / "wsis" / f"{sid}.tif"
        output = args.hest_dir / "coordinates" / "patches" / f"{sid}_patches.h5"
        if not wsi.is_file():
            raise FileNotFoundError(wsi)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Refusing to replace existing coordinates: {output}")

        slide = load_wsi(slide_path=wsi, lazy_init=False)
        slide.segment_tissue(segmentation_model=model, target_mag=model.target_mag,
                             job_dir=str(args.hest_dir / "trident_processed"),
                             device=f"cuda:{args.gpu}", holes_are_tissue=True)
        generated = Path(slide.extract_tissue_coords(
            target_mag=args.mag, patch_size=args.patch_size,
            save_coords=str(args.hest_dir / "coordinates")))
        if generated.resolve() != output.resolve():
            raise ValueError(f"Unexpected TRIDENT output {generated}; expected {output}")
        with h5py.File(output) as handle:
            if "coords" not in handle:
                raise ValueError(f"TRIDENT output lacks /coords: {output}")
            coords = handle["coords"][:]
        if coords.ndim != 2 or coords.shape[1] != 2 or not len(coords) or not np.isfinite(coords).all():
            raise ValueError(f"Invalid patch coordinates: {output}")
        print(f"Wrote {len(coords)} patch coordinates to {output}", flush=True)


if __name__ == "__main__":
    main()

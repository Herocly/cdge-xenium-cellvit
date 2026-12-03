"""Prepare each downloaded HEST sample listed in an experiment YAML."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .config import sample_files

ROOT = Path(__file__).resolve().parents[1]


def _valid_counts(path: Path, python: Path) -> bool:
    code = "import h5py,sys; f=h5py.File(sys.argv[1]); assert 'obs' in f and 'var' in f and 'layers/counts' in f"
    return subprocess.run([str(python), "-c", code, str(path)], capture_output=True).returncode == 0


def _valid_coordinates(path: Path, python: Path) -> bool:
    code = "import h5py,sys; f=h5py.File(sys.argv[1]); n=f['coords']; assert len(n.shape)==2 and n.shape[1]==2 and n.shape[0]>0"
    return subprocess.run([str(python), "-c", code, str(path)], capture_output=True).returncode == 0


def _run(command: list[str]) -> str | None:
    try:
        result = subprocess.run(command)
    except OSError as exc:
        return str(exc)
    return None if result.returncode == 0 else f"exit {result.returncode}"


def prepare_samples(config: dict) -> dict:
    root = config["hest_dir"]
    report = {}
    for sample in config["samples"]:
        sid = sample["sample_id"]
        entry = {"cell_counts": None, "patch_coordinates": None, "problems": []}
        report[sid] = entry
        if any(sample.get(key) is not None for key in ("input_adata", "labels_csv", "teacher_labeled_h5ad")):
            entry["problems"].append("Preparation requires the default source_proc_adata input")
            continue
        source = sample["source_proc_adata"]
        expected = root / "proc_adata" / f"{sid}.h5ad"
        if source != expected:
            entry["problems"].append(f"Preparation only writes the standard HEST path: {expected}")
            continue
        seg = sample_files(config, sample)["nucleus_segmentation"]
        coords = sample_files(config, sample)["patch_coordinates"]
        expected_coords = root / "coordinates" / "patches" / f"{sid}_patches.h5"
        if coords != expected_coords:
            entry["problems"].append(f"Preparation only writes the standard coordinate path: {expected_coords}")
            continue
        if source.is_symlink() or source.parent.is_symlink():
            entry["problems"].append(f"Remove the proc_adata symlink yourself before preparing: {source.parent}")
        elif source.exists():
            if _valid_counts(source, config["image_python"]):
                entry["cell_counts"] = "existing"
            else:
                entry["problems"].append(f"Existing file lacks layers/counts: {source}")
        else:
            command = [str(config["image_python"]), str(ROOT / "tools/prepare_hest_source.py"),
                       "--hest-dir", str(root), "--sample-id", sid,
                       "--minimum-match", str(config.get("min_csv_match_fraction", 0.9))]
            error = _run(command)
            if error:
                entry["problems"].append(f"Cell-count preparation failed for {sid} ({error})")
            else:
                entry["cell_counts"] = "created"
        if coords.is_symlink() or coords.parent.is_symlink():
            entry["problems"].append(f"Remove the coordinate symlink yourself before preparing: {coords}")
        elif coords.exists():
            if _valid_coordinates(coords, config["image_python"]):
                entry["patch_coordinates"] = "existing"
            else:
                entry["problems"].append(f"Existing coordinate file lacks valid /coords: {coords}")
        else:
            trident = config.get("trident_python")
            if not trident or not trident.is_file():
                entry["problems"].append("Set trident_python in the YAML to create patch coordinates")
            else:
                command = [str(trident), str(ROOT / "tools/prepare_hest_patch_coordinates.py"),
                           "--hest-dir", str(root), "--sample-id", sid,
                           "--gpu", str(config.get("trident_gpu", 0)),
                           "--patch-size", str(config.get("patch_size", 256))]
                error = _run(command)
                if error:
                    entry["problems"].append(f"Patch-coordinate preparation failed for {sid} ({error})")
                else:
                    entry["patch_coordinates"] = "created"
    print(json.dumps(report, indent=2))
    return report

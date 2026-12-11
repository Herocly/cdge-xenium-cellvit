# CDGE Xenium to CellViT

This repository prepares downloaded HEST Xenium data, assigns molecular cell labels, and converts H&E images and nucleus segmentations into CellViT training data.

---

## 1. Set up the repository

You need [`uv`](https://docs.astral.sh/uv/getting-started/installation/), Python 3.10 and 3.11, and downloaded HEST files. The install script creates the analysis, CNV, image, and CellViT environments. Install TRIDENT separately if patch coordinates need to be generated (Step A2).

```bash
git clone https://github.com/Herocly/cdge-xenium-cellvit.git cdge-xenium-cellvit
cd cdge-xenium-cellvit

# Set CDGE_TORCH_INDEX_URL if your server requires a specific CUDA wheel index
# e.g. export CDGE_TORCH_INDEX_URL=https://download.pytorch.org/whl/cu118
bash scripts/install.sh
bash scripts/check_install.sh
```

### Optional GPU environment for molecular labeling

The optional GPU worker uses a separate Python 3.12 environment for PCA, neighbor graphs, and Leiden clustering in molecular steps 01, 04, and 12. It does not replace the analysis or CNV environments installed above. On a Linux server with an NVIDIA GPU and CUDA 12 support, create it from the repository root:

```bash
nvidia-smi
uv venv envs/gpu/.venv --python 3.12
uv pip install --python envs/gpu/.venv/bin/python \
  --extra-index-url https://pypi.nvidia.com \
  "numpy==2.3.5" "numba==0.63.0b1" \
  "rapids-singlecell-cu12[rapids]==0.18.1" \
  "cupy-cuda12x==14.2.0" "cudf-cu12==26.10.2" "cuml-cu12==26.10.0" \
  "leidenalg==0.12.0"

envs/gpu/.venv/bin/python - <<'PY'
import cupy as cp
import rapids_singlecell

print("GPU count:", cp.cuda.runtime.getDeviceCount())
print("GPU calculation:", cp.arange(5).sum().item())
PY
```

To run molecular labeling with the GPU worker, use the same experiment YAML as preparation:

```bash
export CDGE_GPU_PYTHON="$(pwd)/envs/gpu/.venv/bin/python"
CONFIG=configs/my_experiment.yaml  # replace with your existing YAML path
envs/cellvit/.venv/bin/python run_pipeline.py --config "$CONFIG" --stage preflight
envs/cellvit/.venv/bin/python run_pipeline.py --config "$CONFIG" --stage molecular
```

In the run directory under the YAML's `output_root`, check `molecular/<ID>/run/status.json` for `"status": "completed"` and `molecular/<ID>/labels.csv` before proceeding to `convert`. The molecular runner checks the GPU environment before starting. Without `CDGE_GPU_PYTHON`, it uses the original CPU implementation. When launched through `run_pipeline.py`, GPU runs receive a separate experiment fingerprint so they cannot reuse cached CPU labels. Keep GPU and CPU outputs separate when comparing results: GPU clustering can change the final labels. On TENX94, the GPU candidate completed all 19 molecular steps; its final labels agreed with an earlier GPU prototype for 83.7% of cells.

---

## 2. Preprocessing Overview

First, `prepare` builds cell-level counts and H&E patch coordinates. Then `preflight → molecular → convert → check → assemble` produces the labeled CellViT dataset.

```
Raw HEST files
  ├── transcripts/<ID>_transcripts.parquet ──┐
  ├── xenium_seg/<ID>_xenium_nucleus_seg.parquet ──┼─► [prepare_hest_source.py] ──► proc_adata/<ID>.h5ad
  └── wsis/<ID>.tif ───────────────────────────────┴─► [prepare_hest_patch_coordinates.py (TRIDENT)] ──► coordinates/patches/<ID>_patches.h5

Integrated Pipeline (run_pipeline.py)
  proc_adata/<ID>.h5ad + xenium_seg + wsis
    └─► [molecular] prepare_hest_cell_input.py ──► hest_label_free_input.h5ad (centroids in µm, raw counts)
                    └─► run.py (latest) ──► export_molecular_labels.py ──► labels.csv
  labels.csv + xenium_seg + coordinates + wsis + metadata
    └─► [convert]   csv_to_cellvit_patches.py ──► images/*.png + labels/*.npy + types.csv + cell_count.csv
    └─► [check]     audit.py ──► audits/patch_compatibility.json
    └─► [assemble]  stages.py ──► cellvit_dataset/{fold0, fold1, dataset_config.yaml, weight_config.yaml}
```

### Expected HEST Directory Layout

Use this HEST directory layout:

```text
<HEST_DIR>/
  transcripts/<ID>_transcripts.parquet         # Downloaded transcripts
  xenium_seg/<ID>_xenium_nucleus_seg.parquet   # Downloaded nucleus polygons
  wsis/<ID>.tif                                # Downloaded H&E WSI
  metadata/<ID>.json                           # Downloaded sample metadata
  proc_adata/<ID>.h5ad                         # Generated cell-level counts
  coordinates/patches/<ID>_patches.h5          # Generated H&E patch coordinates
```

Check the downloaded files, for example TENX94:

```bash
export HEST_DIR=/mnt/workspace/users/emanuele.carelli/temp_data/hest_data_eval
ls -lh "$HEST_DIR/transcripts/TENX94_transcripts.parquet" \
       "$HEST_DIR/xenium_seg/TENX94_xenium_nucleus_seg.parquet" \
       "$HEST_DIR/wsis/TENX94.tif" \
       "$HEST_DIR/metadata/TENX94.json"
```

HEST's `st/<ID>.h5ad` and `patches/<ID>.h5` contain spot-level data. The pipeline uses cell-level counts in `proc_adata/` and tissue patch coordinates in `coordinates/patches/`. If `proc_adata` points to `st`, inspect the link with `readlink "$HEST_DIR/proc_adata"`, then remove the link with `unlink "$HEST_DIR/proc_adata"` before preparing data.

---

### Phase A: Offline HEST Raw-Data Preparation

Use the existing experiment YAML for all stages. Set `trident_python` there if patch coordinates are missing.

```bash
CONFIG=configs/my_experiment.yaml
envs/cellvit/.venv/bin/python run_pipeline.py --config "$CONFIG" --stage prepare
```

`CONFIG` is the path to your existing experiment YAML. `prepare` processes its samples in YAML order, reuses valid outputs, and reports failures by sample. The commands below also accept multiple sample IDs and process them in the order given.

#### Step A1: Build the cell-level expression file (`proc_adata/<ID>.h5ad`)

```bash
envs/image/.venv/bin/python tools/prepare_hest_source.py \
  --hest-dir "$HEST_DIR" --sample-id TENX94 TENX95 TENX96
```

This script counts transcripts per cell and gene, removes unassigned transcripts, applies the teacher's filters (`min_genes >= 10`, then `min_cells >= 20`), and checks at least 90% of cell IDs against `xenium_seg`. It writes raw counts to `proc_adata/<ID>.h5ad` in `X` and `layers["counts"]`.

#### Step A2: Extract H&E patch coordinates (`coordinates/patches/<ID>_patches.h5`)

If the coordinate file is missing, install [TRIDENT](https://github.com/mahmoodlab/TRIDENT) from the repository root:

```bash
git clone https://github.com/mahmoodlab/TRIDENT.git ../TRIDENT
uv venv envs/trident/.venv --python 3.10
uv pip install --python envs/trident/.venv/bin/python -e ../TRIDENT
envs/trident/.venv/bin/python -c "import torch; from trident import load_wsi; from trident.segmentation_models import segmentation_model_factory; assert torch.cuda.is_available(), 'TRIDENT GPU unavailable'"
```

Set `trident_python` in the existing YAML to the absolute path of `envs/trident/.venv/bin/python`, or to an existing TRIDENT environment. The script uses the teacher's HEST tissue segmentation settings and extracts 256-pixel patches at 40×. To run multiple samples directly:

```bash
envs/trident/.venv/bin/python tools/prepare_hest_patch_coordinates.py \
  --hest-dir "$HEST_DIR" --sample-id TENX94 TENX95 TENX96 --gpu 0
```

This script segments each WSI and writes `coordinates/patches/<ID>_patches.h5` with an `N×2` `/coords` array. The direct commands refuse to overwrite existing outputs; use the YAML `prepare` stage to reuse valid outputs.

#### Step A3: Check prepared files

Check the generated files and cell-ID alignment:

```bash
envs/image/.venv/bin/python tools/inspect_hest_input.py \
  --source "$HEST_DIR/proc_adata/TENX94.h5ad" \
  --segmentation "$HEST_DIR/xenium_seg/TENX94_xenium_nucleus_seg.parquet" \
  --coordinates "$HEST_DIR/coordinates/patches/TENX94_patches.h5" \
  --wsi "$HEST_DIR/wsis/TENX94.tif" \
  --metadata "$HEST_DIR/metadata/TENX94.json"
```

---

### Phase B: Run the Integrated Pipeline

Keep using the same `CONFIG` file from preparation. Set `CONFIG` again if you open a new shell. Run `preflight` only after `prepare` reports no problems for the samples in that file.

Run the preprocessing stages sequentially from the repository root:

```bash
envs/cellvit/.venv/bin/python run_pipeline.py --config "$CONFIG" --stage preflight
envs/cellvit/.venv/bin/python run_pipeline.py --config "$CONFIG" --stage molecular
envs/cellvit/.venv/bin/python run_pipeline.py --config "$CONFIG" --stage convert
envs/cellvit/.venv/bin/python run_pipeline.py --config "$CONFIG" --stage check
```

What each preprocessing stage does:

1. **`preflight`** (`integrated_pipeline/check_environment.py`):
   - Probes all four Python environments (`analysis_python`, `cnv_python`, `image_python`, `cellvit_python`), CUDA availability, and `vendor/CDGE` source files.
   - Runs `tools/inspect_hest_input.py` on every sample to verify WSI MPP (`0 < mpp < 10`), polygon validity (`<= 1%` invalid), coordinate bounds, and `>= 90%` cell-ID overlap. Run `molecular` only after `preflight` reports no `problems`.

2. **`molecular`** (`integrated_pipeline/stages.py`):
   - **Build label-free spatial AnnData** (`tools/prepare_hest_cell_input.py`): Reads `proc_adata/<ID>.h5ad` (`layers["counts"]`), drops `UNASSIGNED` or unmatched cells, computes centroids from `xenium_seg` polygons, converts WSI pixel centroids to **microns** using `mpp_x`/`mpp_y` into `obsm["spatial"]`, and writes `hest_label_free_input.h5ad` (with `int32` raw counts and zero precomputed clusters/labels).
   - **Identity preflight** (`tools/check_hest_identity.py`): Rejects spot-level `h5ad` inputs whose cell IDs fail `--min-overlap` (default `0.9`) against `xenium_seg`.
   - **Molecular cell-type labeling** (`run.py run --variant latest`): Runs the clustering + epithelial cell-marker gate pipeline (`experimental_cell_gate/run_all_binary_spa.py`). If interrupted, re-running `--stage molecular` automatically resumes from `status.json`.
   - **Export CSV** (`tools/export_molecular_labels.py`): Joins predictions with `obsm["spatial"]` (`x_source`, `y_source`) to produce `molecular/<ID>/labels.csv` with columns `sample_id,cell_id,x_source,y_source,predicted_class,is_unknown`.
   - *Alternative molecular inputs:* Per sample in YAML, you can bypass parts of this stage by providing `input_adata` (skips `prepare_hest_cell_input.py`), `teacher_labeled_h5ad` (exports teacher Bottom-up labels via `tools/export_teacher_bottomup_labels.py`), or `labels_csv` (skips `molecular` entirely).

3. **`convert`** (`tools/csv_to_cellvit_patches.py`):
   - Joins `labels.csv` to `xenium_seg` polygons by `cell_id` (any segmentation nucleus without a CSV label defaults to `Unknown`).
   - Maps classes to CDGE type IDs: `Neoplastic=1`, `Inflammatory=2`, `Connective_tissue=3`, `Epithelial=5`, `Unknown=11` (and `Background=0`, `Dead=4` in PanNuke evaluation).
   - Wraps `vendor/CDGE/preprocessing_hest/preproce_utils/common.py` with a compatibility fix: **instance IDs are shifted by `+1`** so valid nuclei start at `1` and `0` is strictly reserved for background.
   - Crops `256×256` H&E PNGs and generates `.npy` masks (`inst_map`, `type_map`), `types.csv`, and `cell_count.csv`.
   - Moves any empty/no-nucleus crops into `unlabeled_images/` (verified against `unlabeled_patches.csv`) so `images/` and `labels/` remain strictly 1-to-1 paired.
   - Records SHA-256 hashes and match statistics in `csv_to_cellvit_audit.json`.

4. **`check`** (`integrated_pipeline/audit.py`):
   - Audits every PNG/NPY pair: verifies `256×256` uint8 RGB/opaque-RGBA images, integer mask dtypes, strict `inst_map == 0 <-> type_map == 0` alignment, valid type IDs `{0, 1, 2, 3, 5, 11}`, uniform `type_map` per instance, and exact file coverage in `types.csv` and `cell_count.csv`. Writes `audits/patch_compatibility.json`.

5. **`assemble`** (`integrated_pipeline/stages.py`):
   - Enforces non-empty, **disjoint `cohort` identifiers** between `train` (`fold0`) and `val` (`fold1`) samples.
   - Hardlinks/copies paired PNGs and NPYs with `<sample_id>_` filename prefixes, copies `dataset_config.yaml` from `vendor/CDGE/CellViT/configs/datasets/PanNuke/`, computes `weight_config.yaml` (training class/tissue counts), writes `split_manifest.json`, and atomically publishes `cellvit_dataset/` after full validation.

> **Note on nonstandard layouts & organ names:**
> If your files do not follow the standard `<HEST_DIR>` directory structure, set `nucleus_segmentation`, `patch_coordinates`, `wsi`, or `metadata` directly on each sample in YAML. Also note that `Ovary` is used as the molecular `organ` name, while `Ovarian` is used for CellViT tissue naming.

All outputs are isolated under `<output_root>/<experiment_id>-<config-and-input-fingerprint>/`. Changing the YAML or any input CSV automatically creates a new fingerprinted run directory.

---

## 3. Train and test CellViT

Once both `train` and `val` samples have completed `convert` and `check`, assemble the dataset, run a 1-step smoke test, and launch training:

```bash
envs/cellvit/.venv/bin/python run_pipeline.py --config "$CONFIG" --stage assemble
envs/cellvit/.venv/bin/python run_pipeline.py --config "$CONFIG" --stage smoke
envs/cellvit/.venv/bin/python run_pipeline.py --config "$CONFIG" --stage train
```

- `assemble`: Builds `cellvit_dataset/fold0` (train) and `cellvit_dataset/fold1` (val).
- `smoke`: Runs one training step, saves a checkpoint, and verifies reloading.
- `train`: Trains CellViT-256 using an `Unknown`-aware type-loss adapter (excluding class ID `11` from the 6-class type loss while keeping all nuclei in binary/HV segmentation losses) and saves `model_best.pth` / `model_last.pth`.

For evaluation, set `cellvit.external_test_dataset` in your YAML to a prepared PanNuke-format test set and run:

```bash
envs/cellvit/.venv/bin/python run_pipeline.py --config "$CONFIG" --stage evaluate
```

`evaluate` reports four-class conditional classification F1 at the reference nucleus positions supplied by the test set (skipping PanNuke `Dead` nuclei and reporting how many were skipped). Once `train`, `val`, and `external_test_dataset` are configured, `--stage all` runs all stages end-to-end.

---

## 4. Compare Bottom-up and our method

Run our method with the existing experiment YAML. For a separate teacher Bottom-up comparison, see [configs/integrated.bottomup.example.yaml](configs/integrated.bottomup.example.yaml) for the `teacher_labeled_h5ad` setting. Keep the same HEST samples, H&E images, nucleus polygons, Train/Validation cohort split, CellViT checkpoint, and training hyperparameters across both runs, giving each its own `experiment_id`.

Record the `Neoplastic` / `Inflammatory` / `Connective_tissue` / `Epithelial` / `Unknown` counts and how many nuclei enter training, then evaluate both models on the same external test dataset.

---

## 5. Repository Structure

| Path | What is there |
| --- | --- |
| `run_pipeline.py`, `integrated_pipeline/` | Integrated pipeline CLI, config/hashing, stage orchestration, audits, and CellViT training |
| `base/methods/current/`, `experimental_cell_gate/`, `run.py` | Molecular cell-type labeling method and CLI |
| `tools/` | Offline HEST preparation (`prepare_hest_source.py`, `prepare_hest_patch_coordinates.py`), input inspection, label export, and CellViT patch conversion |
| `configs/` | YAML and JSON configuration examples |
| `envs/`, `scripts/` | Locked `uv` environments, installation, and verification scripts |
| `tests/` | Unit tests and real-data smoke checks |
| `vendor/CDGE/` | Teacher's CellViT model, PanNuke loader, and HEST patch writer |
| `docs/` | Detailed architecture, method, and verification notes (see [docs/INTEGRATED_CELLVIT_PIPELINE.md](docs/INTEGRATED_CELLVIT_PIPELINE.md)) |

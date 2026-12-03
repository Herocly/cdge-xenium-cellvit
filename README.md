# CDGE Xenium to CellViT

This repository integrates **HEST Xenium spatial transcriptomics**, **cell-level molecular labeling**, and **CellViT-256** training/evaluation. It starts from HEST Xenium files already on your server, converts raw transcripts and WSI tissue into registered cell-level inputs and labeled H&E patches, and trains CellViT with an `Unknown`-aware loss adapter. It does not download HEST data or pretrained weights.

---

## 1. Set up the repository

You need [`uv`](https://docs.astral.sh/uv/getting-started/installation/), Python 3.10 and 3.11, and local HEST files. The install script creates four isolated virtual environments (`envs/analysis`, `envs/cnv`, `envs/image`, and `envs/cellvit`). It does not install TRIDENT; see Step A2 below if a sample has no usable patch-coordinate file.

```bash
git clone https://github.com/Herocly/cdge-xenium-cellvit.git cdge-xenium-cellvit
cd cdge-xenium-cellvit

# Set CDGE_TORCH_INDEX_URL if your server requires a specific CUDA wheel index
# e.g. export CDGE_TORCH_INDEX_URL=https://download.pytorch.org/whl/cu118
bash scripts/install.sh
bash scripts/check_install.sh
```

If you already cloned the repository, run `git pull` instead of cloning again.

---

## 2. Preprocessing Overview

Preprocessing is split into two phases:

1. **Offline HEST Raw-Data Preparation (one-time per sample):** Converts raw HEST transcripts into filtered cell-level count matrices (`proc_adata/<ID>.h5ad`) and extracts tissue patch coordinates from the H&E WSI (`coordinates/patches/<ID>_patches.h5`).
2. **Integrated Pipeline Preprocessing (`preflight` → `molecular` → `convert` → `check` → `assemble`):** Builds label-free spatial AnnData, runs molecular cell-type labeling, rasterizes HEST nucleus polygons into 256×256 CellViT PNG/NPY patches, audits every pair, and assembles cohort-separated `fold0` (train) / `fold1` (val) datasets.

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

Set `HEST_DIR` to the shared HEST root containing these directories:

```text
<HEST_DIR>/
  transcripts/<ID>_transcripts.parquet         # Raw transcript table (cell_id, feature_name)
  xenium_seg/<ID>_xenium_nucleus_seg.parquet   # Nucleus polygons indexed by Xenium cell_id (WSI pixels)
  wsis/<ID>.tif                                # Registered H&E WSI with valid MPP metadata
  metadata/<ID>.json                           # Sample metadata containing "tissue" or "organ"
  proc_adata/<ID>.h5ad                         # Generated in Step 2.1 (per-cell raw counts)
  coordinates/patches/<ID>_patches.h5          # Generated in Step 2.2 (/coords Nx2 array)
```

Verify the four raw input files for a sample (e.g., `TENX94`) before starting:

```bash
HEST_DIR=/path/to/hest_data
ls -lh "$HEST_DIR/transcripts/TENX94_transcripts.parquet" \
       "$HEST_DIR/xenium_seg/TENX94_xenium_nucleus_seg.parquet" \
       "$HEST_DIR/wsis/TENX94.tif" \
       "$HEST_DIR/metadata/TENX94.json"
```

> **Important pitfalls to avoid:**
> - **`st/<ID>.h5ad` is NOT cell-level input:** HEST's `st/` directory holds spatial spots. If `proc_adata` is a symlink to `st` (check with `ls -ld "$HEST_DIR/proc_adata"` and `readlink "$HEST_DIR/proc_adata"`), remove **only the symlink** via `unlink "$HEST_DIR/proc_adata"`—never delete `st/`.
> - **`patches/<ID>.h5` is NOT patch coordinates:** HEST's `patches/` holds spot image crops. Linking it into `coordinates/patches/` will not produce the `/coords` array expected by this pipeline.

---

### Phase A: Offline HEST Raw-Data Preparation

Use Ema's existing experiment YAML for every stage. It already lists the samples and HEST root. If a sample is missing patch coordinates, the only additional setting needed for preparation is `trident_python`, pointing to the Python environment where TRIDENT is installed. Set `CONFIG` to the path of that existing YAML, then run:

```bash
CONFIG=/path/to/your/existing-experiment.yaml
envs/cellvit/.venv/bin/python run_pipeline.py --config "$CONFIG" --stage prepare
```

`prepare` handles the samples sequentially in YAML order. It creates `proc_adata/<ID>.h5ad` and `coordinates/patches/<ID>_patches.h5` for each sample, checks existing outputs before reusing them, continues to the next sample after a failure, and exits nonzero if any sample has a problem. It never removes symlinks; Ema must check and remove any incorrect links himself. The individual commands below remain available for one-sample work.

#### Step A1: Build the cell-level expression file (`proc_adata/<ID>.h5ad`)

```bash
envs/image/.venv/bin/python tools/prepare_hest_source.py \
  --hest-dir "$HEST_DIR" --sample-id TENX94
```

What `prepare_hest_source.py` does:
- Reads only `cell_id` and `feature_name` from `transcripts/<ID>_transcripts.parquet` to keep memory usage low.
- Drops unassigned transcripts (`cell_id` equal to `-1`, `"-1"`, or empty) and aggregates counts into a sparse `(cells × genes)` matrix.
- Applies the teacher's quality filters: **`min_genes >= 10` per cell**, then **`min_cells >= 20` per gene**.
- Checks that at least `90%` (`--minimum-match 0.9`) of remaining `cell_id`s exist in `xenium_seg/<ID>_xenium_nucleus_seg.parquet`.
- Writes `proc_adata/<ID>.h5ad` with integer raw counts in both `X` and `layers["counts"]` (normalization and clustering are deferred to the `molecular` stage). Refuses to overwrite an existing file or symlink.

#### Step A2: Extract H&E patch coordinates (`coordinates/patches/<ID>_patches.h5`)

If `coordinates/patches/<ID>_patches.h5` already exists with a nonempty `N×2` `/coords` array, `prepare` reuses it and does not need TRIDENT. An existing invalid file is reported as an error, not overwritten. If the file is missing, install [Mahmood Lab TRIDENT](https://github.com/mahmoodlab/TRIDENT) in a Python environment with a working GPU. From this repository's root, one way to follow its source-install instructions using the already required `uv` is:

```bash
git clone https://github.com/mahmoodlab/TRIDENT.git ../TRIDENT
uv venv envs/trident/.venv --python 3.10
uv pip install --python envs/trident/.venv/bin/python -e ../TRIDENT
envs/trident/.venv/bin/python -c "import torch; from trident import load_wsi; from trident.segmentation_models import segmentation_model_factory; assert torch.cuda.is_available(), 'TRIDENT GPU unavailable'"
```

If TRIDENT is already installed elsewhere, use that environment instead. In the existing experiment YAML, set `trident_python` to the **absolute path** of its `bin/python` (for the commands above, `<repository-absolute-path>/envs/trident/.venv/bin/python`). The repository's `install.sh` and `check_install.sh` do not install or check this optional environment. An import and GPU check does not prove that tissue segmentation succeeds on a particular WSI; confirm the generated coordinates with Step A3. The preparation script uses the teacher's settings: HEST tissue segmentation (`model_name="hest"`, `confidence_thresh=0.5`, `holes_are_tissue=True`), `40×` magnification, and `256`-pixel patches. To run it for one sample directly:

```bash
envs/trident/.venv/bin/python tools/prepare_hest_patch_coordinates.py \
  --hest-dir "$HEST_DIR" --sample-id TENX94 --gpu 0
```

What `prepare_hest_patch_coordinates.py` does:
- Segments tissue on `wsis/<ID>.tif` (saving intermediate segmentation artifacts under `<HEST_DIR>/trident_processed/`).
- Extracts non-overlapping `256×256` tissue patch coordinates at `40×` (`--mag 40 --patch-size 256`).
- Writes `coordinates/patches/<ID>_patches.h5` containing a finite `N×2` `/coords` dataset. Refuses to overwrite an existing coordinate file.

#### Step A3 (Optional): Read-only HEST contract inspection

You can validate all files and cell-ID alignment for a single sample before configuring an experiment:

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

Use [configs/integrated.example.yaml](configs/integrated.example.yaml) for our molecular labels and [configs/integrated.bottomup.example.yaml](configs/integrated.bottomup.example.yaml) for the teacher's Bottom-up labels (`teacher_labeled_h5ad`). Keep the same HEST samples, H&E images, nucleus polygons, Train/Validation cohort split, CellViT checkpoint, and training hyperparameters across both runs, giving each its own `experiment_id`.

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

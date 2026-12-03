# CDGE Xenium to CellViT

This pipeline starts with **HEST Xenium files already on your server**. It turns transcripts into cell-level counts, matches cells to nuclei in the H&E image, and prepares labeled patches for CellViT. It does not download HEST data.

## Set up the repository

On the server, clone this repository or update an existing checkout. You need `uv`, Python 3.10 and 3.11, and the HEST files. The install script sets up the molecular, image, and CellViT environments; install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) first if needed.

```bash
git clone https://github.com/Herocly/cdge-xenium-cellvit.git cdge-xenium-cellvit
cd cdge-xenium-cellvit
bash scripts/install.sh
bash scripts/check_install.sh
```

If you already cloned the repository, run `git pull` there instead of cloning again.

## Prepare one HEST sample

HEST keeps all samples in shared directories. Set the path to the folder that contains `transcripts/`, `xenium_seg/`, `wsis/`, and `metadata/`. For TENX94, check these four files first:

```bash
HEST_DIR=/mnt/workspace/users/emanuele.carelli/temp_data/hest_data_eval
ls -lh "$HEST_DIR/transcripts/TENX94_transcripts.parquet" \
       "$HEST_DIR/xenium_seg/TENX94_xenium_nucleus_seg.parquet" \
       "$HEST_DIR/wsis/TENX94.tif" \
       "$HEST_DIR/metadata/TENX94.json"
```

`st/TENX94.h5ad` contains spatial spots. It is not the cell-level input for this pipeline. If `proc_adata` is a symlink to `st`, check it with `ls -ld "$HEST_DIR/proc_adata"` and `readlink "$HEST_DIR/proc_adata"`. Remove **only that symlink** with `unlink "$HEST_DIR/proc_adata"`; do not remove `st/` or any downloaded files. The preparation command refuses to replace an existing H5AD or symlink.

### 1. Make the cell-level expression file

```bash
envs/image/.venv/bin/python tools/prepare_hest_source.py \
  --hest-dir "$HEST_DIR" --sample-id TENX94
```

This reads `transcripts/TENX94_transcripts.parquet`, counts transcripts by cell and gene, applies the teacher's minimum 10 genes per cell and 20 cells per gene filters, and checks the cell IDs against `xenium_seg/TENX94_xenium_nucleus_seg.parquet`. It writes `proc_adata/TENX94.h5ad` with integer raw counts in `layers["counts"]`. It does not use `st/TENX94.h5ad`; the molecular stage performs its own normalization and clustering.

### 2. Make the H&E patch coordinates

The teacher used [TRIDENT](https://github.com/mahmoodlab/TRIDENT) with HEST tissue segmentation, 40× magnification, and 256-pixel patches. TRIDENT is a separate installation; run this command with the Python environment where it is installed:

```bash
/path/to/trident/python tools/prepare_hest_patch_coordinates.py \
  --hest-dir "$HEST_DIR" --sample-id TENX94 --gpu 0
```

This reads `wsis/TENX94.tif` and writes `coordinates/patches/TENX94_patches.h5` containing `/coords`. It needs a GPU and refuses to replace an existing coordinate file. HEST's `patches/TENX94.h5` holds spot image patches; linking that file into `coordinates/patches/` does not generate the coordinates used here.

### 3. Configure and check the sample

```bash
cp configs/integrated.example.yaml configs/my_experiment.yaml
```

Set `hest_dir` in the YAML to the same absolute path as `HEST_DIR`. For a first test, keep **only TENX94** in `samples` and set its `organ: Breast`, a source `cohort`, and `split: train`. A single-sample preflight warns that Train and Validation are not yet both present; it still checks the sample. List other samples only after preparing their files. The example paths are relative to the YAML file; absolute paths also work.

Run these commands from the repository root with the same YAML:

```bash
envs/cellvit/.venv/bin/python run_pipeline.py --config configs/my_experiment.yaml --stage preflight
envs/cellvit/.venv/bin/python run_pipeline.py --config configs/my_experiment.yaml --stage molecular
envs/cellvit/.venv/bin/python run_pipeline.py --config configs/my_experiment.yaml --stage convert
envs/cellvit/.venv/bin/python run_pipeline.py --config configs/my_experiment.yaml --stage check
```

Run `molecular` only after `preflight` reports no `problems`. `molecular` creates cell labels, `convert` makes image/label patches, and `check` verifies them. Results and logs go under `<output_root>/<experiment_id>-<run ID>/`. If a long molecular run stops, repeat the same command to resume saved stages.

The expected input files for each sample are `proc_adata/<ID>.h5ad`, `xenium_seg/<ID>_xenium_nucleus_seg.parquet`, `coordinates/patches/<ID>_patches.h5`, `wsis/<ID>.tif`, and `metadata/<ID>.json`. For nonstandard locations, set `nucleus_segmentation`, `patch_coordinates`, `wsi`, or `metadata` in that sample's YAML. You may also supply a prepared `input_adata`, existing `labels_csv`, or completed `teacher_labeled_h5ad` instead of generating molecular labels.

## Train and test CellViT

After the Train and Validation samples have labels and patches, run:

```bash
envs/cellvit/.venv/bin/python run_pipeline.py --config configs/my_experiment.yaml --stage assemble
envs/cellvit/.venv/bin/python run_pipeline.py --config configs/my_experiment.yaml --stage smoke
envs/cellvit/.venv/bin/python run_pipeline.py --config configs/my_experiment.yaml --stage train
```

`assemble` puts Train patches in `fold0` and Validation patches in `fold1`. `smoke` runs one training step, saves a model, and loads it again. `train` runs the full training and saves checkpoints.

For the final test, set `cellvit.external_test_dataset` in the YAML to a prepared PanNuke-format test set. Then run:

```bash
envs/cellvit/.venv/bin/python run_pipeline.py --config configs/my_experiment.yaml --stage evaluate
```

`evaluate` reports four-class F1 at the nucleus positions supplied by the test set. It skips PanNuke Dead nuclei and reports how many were skipped. Detection and segmentation have their own evaluations. After the split and test set are set up, `--stage all` runs the stages in order.

## Compare Bottom-up and our method

Use [the main example](configs/integrated.example.yaml) for our labels and [the Bottom-up example](configs/integrated.bottomup.example.yaml) for the teacher's labels. Use the same HEST samples, H&E images, nucleus shapes, Train/Validation split, CellViT checkpoint, and training settings in both runs. Give each run its own `experiment_id`.

Record the C/I/E/N and Unknown counts and how many nuclei enter training. Then test both models on the same dataset. The training loop in this repository is simpler than the teacher's original loop, so use this loop for both runs.

## Where to look

| Path | What is there |
| --- | --- |
| `run_pipeline.py`, `integrated_pipeline/` | The pipeline commands and CellViT training code |
| `base/methods/current/`, `experimental_cell_gate/`, `run.py` | Our molecular labeling method |
| `tools/` | HEST checks, label export, and patch conversion |
| `configs/` | YAML examples |
| `envs/`, `scripts/` | Installation and environment checks |
| `tests/` | Small code checks |
| `vendor/CDGE/` | The teacher's CellViT and HEST processing code |

For file formats and more detail on each stage, see [the pipeline guide](docs/INTEGRATED_CELLVIT_PIPELINE.md).

# MedSAM2 vs. EoMT for liver tumor segmentation on WAW-TACE (CAP 6545)

Code for comparing a fully automatic EoMT (fine-tuned on 1 to 179 labeled patients) with zero-shot MedSAM2 given
ground-truth-derived box prompts, and for a hybrid in which EoMT proposes the boxes and MedSAM2 segments them.
Dataset: [WAW-TACE](https://zenodo.org/records/12741586) (multiphase liver CT with tumor masks).

This README covers setup and how to run the code. Results are in the project report; the detailed experiment
log is in [docs/experiment_log.md](docs/experiment_log.md).

## Repository layout

| Path | Content |
|---|---|
| `config.py` | All settings: paths, seed, CT window, split ratios, pinned model versions, prompt conditions, hybrid threshold grid |
| `download_data.py` | WAW-TACE downloader (Zenodo API, resumable, MD5-verified, selective extraction) |
| `process_data.py` | Inventory and matching of CTs and masks, patient-level splits, QC figures, preprocessing cache |
| `fetch_medsam2.py`, `fetch_eomt.py` | Clone the pinned MedSAM2 / EoMT code and download the verified checkpoints |
| `run_medsam2.py` | Zero-shot MedSAM2 with oracle boxes (exact, mild, strong) |
| `train_eomt.py`, `eomt_data.py`, `eval_eomt.py`, `run_eomt_sweep.py` | EoMT fine-tuning, data module, 3D evaluation, training-size sweep |
| `run_hybrid.py` | Hybrid pipeline (EoMT mask components become MedSAM2 box prompts) |
| `metrics.py` | Shared 3D Dice, IoU, HD95, bootstrap confidence intervals |
| `analyze_eomt.py`, `analyze_errors.py`, `analyze_hybrid.py` | Learning curve, error decomposition, hybrid threshold and volume tables |
| `make_figures.py`, `make_case_figures.py`, `make_diagrams.py`, `make_report_figures.py` | Figure scripts |
| `manifests/` | Frozen inventory, exclusions and patient-level splits (`splits.json`, seed 42) |
| `reports/medsam2/` | Finished MedSAM2 runs used as the reference by the analysis scripts |
| `figures/` | Figures and summary tables (see below) |
| `tests/` | Unit tests (`python -m pytest -q tests`) |
| `docs/` | Experiment log and the original implementation roadmap |
| `oup-authoring-template.tex`, `reference.bib` | LaTeX source of the report |

`data/`, `checkpoints/`, `results/`, `MedSAM2/` and `EoMT/` are created locally and are not committed.

## Requirements

- Linux or macOS, an NVIDIA GPU for MedSAM2 inference and EoMT training (CPU is enough for the tests and the figure scripts).
- About 21 GB of free disk for the first two CT archives, about 20 GB more for archives 3/4 and 4/4 (extension).
- Conda. Two environments are used because MedSAM2 needs numpy >= 2 and torch 2.5.1, while EoMT pins torch 2.7.0.

## Setup

### MedSAM2 environment (MedSAM2 inference, hybrid, preprocessing, analysis)

```bash
conda create -n medsam2 python=3.12 -y && conda activate medsam2
# choose the CUDA wheel index that matches `nvidia-smi`
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install "numpy>=2.0.1" SimpleITK nibabel pandas scipy scikit-image matplotlib requests tqdm pytest hydra-core iopath pillow
python fetch_medsam2.py                         # pinned clone into MedSAM2/ + SHA-256-checked checkpoint (--dry-run to preview)
pip install --no-build-isolation -e MedSAM2     # builds against the installed torch
python -m pytest -q tests
```

### EoMT environment (EoMT training and evaluation only)

```bash
python fetch_eomt.py                            # pinned clone into EoMT/ + verified ADE20K-pretrained EoMT-L checkpoint (1.26 GB)
conda create -n eomt python==3.13.2 -y && conda activate eomt
pip install -r EoMT/requirements.txt
pip install SimpleITK pandas scipy pytest requests
python -m pytest -q tests                       # tests that need torch run only in this environment
```

Paths can be changed in `config.py` or with the environment variables `WAWTACE_RAW_DIR`, `WAWTACE_CACHE_DIR`,
`WAWTACE_MODELS_DIR`, `WAWTACE_OUTPUT_DIR` and `MEDSAM2_DIR`.

## Data

```bash
python download_data.py --dry-run               # lists URLs, sizes, MD5s and the disk check; downloads nothing
python download_data.py                         # metadata CSV, tumor masks ZIP, CT archives 1/4 and 2/4 (about 20.9 GB)
```

Downloads go to `data/raw/` by default. The ZIPs stay intact; individual members can be inspected or extracted with
`--list <zip>` and `--extract <zip> [--pattern ...]`.

Build the inventory, the frozen split and the preprocessing cache (MedSAM2 environment):

```bash
python process_data.py manifest                 # manifests/inventory.csv, excluded.csv
python process_data.py splits                   # manifests/splits.json and splits.csv (seed 42, nested train subsets)
python process_data.py qc --n 12                # QC overlays
python process_data.py preprocess               # HU audit, liver window, uint8 cache in data/cache/
```

The repository already contains the frozen `manifests/`, so the split is reproduced exactly; regenerate it only to
verify. Preprocessing is deterministic and refuses a cache built with a different window.

### Extension: archives 3/4 and 4/4 (more training patients)

```bash
python download_data.py --files ct_scans_3_4_wawtace_09_05_24.zip ct_scans_4_4_wawtace_09_05_24.zip
python process_data.py manifest   --extension --out-dir manifests_ext
python process_data.py preprocess --eval-set primary --out-dir manifests_ext
python process_data.py splits     --extend-from manifests/splits.json --audit-csv manifests_ext/preprocess_audit.csv --out-dir manifests_ext
```

The validation and test patients and the first 68 training patients are unchanged; new patients are only appended to the training set.

## Running the experiments

### 1. MedSAM2 with oracle boxes (MedSAM2 environment)

```bash
python run_medsam2.py --split val --limit 1 --device cuda   # smoke test
python run_medsam2.py --split val --device cuda --hd95
python run_medsam2.py --split test --device cuda            # final run, guarded against configuration changes
```

Outputs go to `results/medsam2/<run>/` (per-patient and per-lesion metrics, every prompt, config snapshot).
The runs used in the report are stored in `reports/medsam2/`.

### 2. EoMT fine-tuning (EoMT environment)

```bash
python train_eomt.py --n-patients 5 --steps 6000 --dry-run  # shows the exact configuration
python run_eomt_sweep.py --dry-run                          # lists all jobs of the learning-curve sweep
python run_eomt_sweep.py --gpus 0 1                         # train, select on validation, prune weights
python run_eomt_sweep.py --sizes 100 all --manifest-dir manifests_ext --prefix ext --gpus 0 1   # extension
python eval_eomt.py --run-dir results/eomt/ext_nall --split test --hd95   # test, validation-chosen checkpoint only
```

`eval_eomt.py --select` scores every checkpoint on the validation patients and records the best one; the test split
refuses any other checkpoint.

### 3. Hybrid (EoMT proposes, MedSAM2 segments)

```bash
python eval_eomt.py --run-dir results/eomt/ext_nall --split val      # EoMT environment: validation masks
python run_hybrid.py --eomt-run results/eomt/ext_nall --split val --device cuda    # MedSAM2 environment: selects the minimum proposal volume
python run_hybrid.py --eomt-run results/eomt/ext_nall --split test --device cuda
```

### 4. Analysis and figures (MedSAM2 environment)

```bash
python analyze_eomt.py   --out-dir figures                                   # learning curve and tables
python analyze_errors.py --run-dir results/eomt/ext_nall --out-dir figures/errors_ext_nall
python analyze_hybrid.py --hybrid-dir results/hybrid/ext_nall --out-dir figures
python make_case_figures.py --out-dir figures/cases                          # needs the CT cache and the finished test runs
python make_diagrams.py --out-dir figures
python make_report_figures.py --out-dir figures/report
```

The analysis scripts read the finished runs from `results/` and the MedSAM2 reference from
`reports/medsam2/test-unbounded/volume_metrics.csv`. `make_case_figures.py` is the only script that needs the CT cache.

## Figures

All figures used in the report are in `figures/`:

| File | Content |
|---|---|
| `figures/report/fig_r_pipeline.png` | Hybrid pipeline diagram (Figure 1) |
| `figures/report/fig_r_learning.png` | EoMT learning curve against training patients, with MedSAM2 references (Figure 2) |
| `figures/report/fig_r_patients.png` | Per-patient test Dice of MedSAM2, EoMT and the hybrid (Figure 3) |
| `figures/report/fig_r_cases.png` | Best and worst test cases (Figure 4) |
| `figures/report/fig_r_threshold.png` | Hybrid and same-filter EoMT against the minimum proposal volume (Figure 5) |
| `figures/report/fig_r_proposals.png` | EoMT proposal volume against the volume MedSAM2 draws (Figure 6) |
| `figures/cases/*.png`, `cases.csv` | Full case figures (CT, ground truth, MedSAM2, EoMT, hybrid) for patients 5, 39, 81, 83, 134 |
| `figures/fig_hybrid_pipeline.png`, `fig_hybrid_threshold.png`, `fig_hybrid_proposals.png` | Slide-size versions of the hybrid figures |
| `figures/fig_learning_curve.png`, `fig_learning_curve_slide.png` | Learning curve (analysis and slide version) |
| `manifests/qc_overlays.png`, `qc_summary.png`, `diagnose_cases.png` | Data QC and the exclusion diagnosis |

Summary tables behind the figures: `figures/eomt_learning_curve.csv`, `eomt_by_size_bin.csv`,
`eomt_vs_medsam2_per_patient.csv`, `hybrid_threshold_table.csv`, `hybrid_volume_agreement.csv` and
`errors_ext_nall/{patient_errors,lesion_errors}.csv`.

## Reproducibility notes

- Split: patient level, seed 42, frozen in `manifests/splits.json` (68 train, 14 validation, 14 test for the primary set).
- All choices (checkpoint, hybrid threshold) are made on validation patients; the test split is evaluated once per model.
- Model code and checkpoints are pinned by commit and SHA-256 in `config.py`.
- Training used mixed precision and `torch.compile` on NVIDIA RTX 5000 Ada GPUs; reruns on other hardware may differ slightly.

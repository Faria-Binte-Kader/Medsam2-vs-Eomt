# CAP 6545: MedSAM2 (oracle-box prompted) vs. EoMT on WAW-TACE liver tumor CT

The MedSAM2 baseline gets a box derived from the ground-truth mask, so it is a *prompted* result,
not a fully automatic one.

## Files
- `config.py` – paths, seed, device, CT window, split ratios, MedSAM2 pins, prompt perturbations
- `fetch_medsam2.py` – clones MedSAM2 at the pinned commit, downloads and SHA-256-checks `MedSAM2_latest.pt`
- `download_data.py` – WAW-TACE downloader: Zenodo API URLs/MD5s, resumable, retried, atomic, disk check, safe selective ZIP extraction
- `process_data.py` – archive inspection, manifest/matching, splits, QC figures, preprocessing cache
- `run_medsam2.py` – zero-shot MedSAM2 evaluation (oracle-prompted baseline)
- `fetch_eomt.py`, `eomt_data.py`, `train_eomt.py`, `eval_eomt.py` – EoMT fine-tuning on slices of the frozen TRAIN patients and 3D evaluation (below)
- `run_eomt_sweep.py`, `analyze_eomt.py` – the EoMT sweep (train, select on validation, prune) and the learning-curve analysis against MedSAM2
- `run_hybrid.py` – hybrid pipeline: EoMT mask components become MedSAM2 box prompts (fully automatic; MedSAM2 env)
- `analyze_hybrid.py`, `make_diagrams.py` – hybrid threshold table / figures / volume agreement from a finished hybrid run; the hybrid pipeline diagram
- `make_case_figures.py` – report figures: the same test cases for MedSAM2 (exact box), EoMT and the hybrid (best / worst / largest gain / largest loss)
- `analyze_errors.py` – diagnostic error decomposition of a finished EoMT run (uses ground truth; explains, never tunes)
- `metrics.py`, `make_figures.py` – shared metrics; slide figures from a finished run
- `tests/`

## Setup (two conda envs, kept separate)
MedSAM2's `setup.py` needs numpy>=2.0.1 and torch>=2.5.1, so EoMT has its own env (EoMT pins torch 2.7.0).

```bash
# MedSAM2 env (versions are the ones MedSAM2 documents; use a CUDA wheel index matching `nvidia-smi`)
conda create -n medsam2 python=3.12 -y && conda activate medsam2
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install numpy>=2.0.1 SimpleITK nibabel pandas scipy scikit-image matplotlib requests tqdm pytest hydra-core iopath pillow
python fetch_medsam2.py            # add --dry-run to preview
pip install --no-build-isolation -e MedSAM2   # compiles the optional CUDA extension against YOUR torch; without --no-build-isolation pip builds against a different torch and `_C.so` fails to load
python -m pytest -q tests

# EoMT env: see "EoMT fine-tuning" below (python 3.13.2, torch 2.7.0)
```

Paths can be changed in `config.py` or with env vars `WAWTACE_RAW_DIR`, `WAWTACE_CACHE_DIR`,
`WAWTACE_MODELS_DIR`, `WAWTACE_OUTPUT_DIR`, `MEDSAM2_DIR`.

## Download data
```bash
python download_data.py --dry-run          # URLs, sizes, MD5s, disk check; downloads nothing
python download_data.py                    # metadata CSV + tumor masks ZIP + CT archives 1/4 and 2/4 (~20.9 GB)
python download_data.py --list ct_scans_1_4_wawtace_09_05_24.zip       # inspect members
python download_data.py --extract tumor_masks_wawtace_v1_08_05_2024.zip
python download_data.py --extract ct_scans_1_4_wawtace_09_05_24.zip --pattern "<fnmatch pattern>"
```

## Inventory, splits, QC
```bash
python process_data.py manifest      # manifests/inventory.csv + excluded.csv
python process_data.py splits        # manifests/splits.json + splits.csv
python process_data.py qc --n 12     # manifests/qc_overlays.png + qc_summary.png
python process_data.py diagnose      # read-only: why annotated cases were excluded + lesion components
```

## Data and split (CT archives 1/4 + 2/4, seed 42, 70/15/15)
- 411 CT scans; **96 usable patient-phase-mask tuples** (96 patients): arterial 46, portal 40, delayed 9, native 1. 173 lesion instances (1 to 6 per tuple).
- Split: **68 train / 14 val / 14 test**. Test: arterial 8, portal 4, delayed 2. Nested train subsets: 1, 2, 5, 10, 20, 68.
- Union tumor volume: median 38 mL, range 1.4 to 942 mL (<10 mL: 11, 10-50 mL: 44, >=50 mL: 41 tuples).
- 17 annotated tuples excluded: 14 mask-grid mismatches (not resampled because alignment cannot be verified; patients 24, 26, 27, 31, 44, 53, 65, 84, 86, 88, 92, 96, 99, 158) and 3 with extra mask label values (patients 72, 119: {0, 2}; 121: {0, 1, 2}). The meaning of label 2 is not documented in what we have, so it is not remapped.
- Also logged: patient 7 duplicate instance dropped, stray `63_1_0.nrrd` (identical bytes) ignored, 120 masks whose CT is in archives 3/4 or 4/4.
- 298 scans have no mask for their phase: unannotated, not treated as tumor-negative.
- 83+ scans store `scl_inter = -1024`; read CTs only through SimpleITK (it applies the scaling).
- 24 QC overlays (two runs) checked by eye: masks sit on lesions.

The sections below record what was done afterwards: preprocessing, the frozen MedSAM2 baseline, and the EoMT learning curve.

## Secondary evaluation set (decided after `diagnose`)
The frozen split uses only the 96 strict (primary) patients. Twelve more annotated patients that failed the strict checks were reviewed by eye
(`manifests/diagnose_cases.png`) and form a **separate secondary set**, reported separately and never used for training, validation or model selection
(rules in `config.SECONDARY_RULES`, output in `manifests/secondary.csv`):
- 72, 119: the tumor mask uses label 2 instead of 1 (single-label files outlining a visible mass), so nonzero = tumor.
- 24, 26, 44, 53, 86, 96, 99, 158: mask drawn on a different grid; resampled (nearest neighbour, through physical space) onto its own phase's CT, volume change within 10%.
- 84, 92: both of the above.
Still excluded: 27, 31, 65, 88 (unverifiable or inconsistent grids) and 121 (one file with labels 1 and 2 of unknown meaning).

Findings worth reporting as limitations: the phase digit in a mask filename is not always the phase the mask was drawn on (in 11 of the 14 grid-mismatch patients the mask grid equals a different phase of the same patient), and 25 of the 96 primary CTs have a grid identical to another phase of the same patient, so geometry alone cannot prove which phase the mask was drawn on.

## Preprocessing
```bash
python process_data.py preprocess --limit 1          # one volume end to end (debug)
python process_data.py preprocess                    # all primary + secondary cases -> $WAWTACE_CACHE_DIR (default data/cache)
```
Per case it audits the HU range after SimpleITK applies the NIfTI scaling (air reaches about -1000, tumor median plausible, integer-valued), windows to uint8
(`config.HU_WINDOW`, default -140..260), caches `case.npz` (windowed CT, union mask, instance masks) and `meta.json` (source files, native geometry,
window, software versions, git commit), and writes `manifests/preprocess_audit.csv`. Volumes failing the audit are flagged and not cached.
The model-side input (gray to RGB, 512 resize, ImageNet normalisation) is built at inference time by `to_medsam2_input`, and predictions are mapped back
to the CT's spacing/origin/direction by `restore_to_native` / `write_native_mask`. A cache built with a different window or version is refused.

## MedSAM2 zero-shot, oracle-localization prompted (`run_medsam2.py`)
This is a **prompted** baseline: the only ground-truth information the model sees is the box prompt. Predictions are never corrected with ground truth.
```bash
python run_medsam2.py --split val --dry-run                 # prompts only, no model (writes results/medsam2/val_dryrun/prompts.jsonl)
python run_medsam2.py --split val --limit 1 --device cuda   # smoke test on one validation volume
python run_medsam2.py --split val --device cuda --hd95      # development on val
python run_medsam2.py --split test --device cuda            # final frozen test run (see guard below)
python run_medsam2.py --split secondary --device cuda       # secondary set, reported separately
```
Prompt policy (`config.PROMPT`, fixed before any test run): each lesion = a 26-connected component of an instance mask; key slice = axial slice
with that lesion's largest GT area; box = tight in-plane extent `[x_min, y_min, x_max, y_max]` (inclusive pixels) on that slice; the box is given on the
key slice and propagated through the whole volume forward, then in reverse (as upstream `medsam2_infer_3D_CT.py`); each lesion's prediction keeps its largest
3D component (as upstream); the volume prediction is the union over lesions. Conditions `exact`, `mild`, `strong` pad, translate and jitter the box in
pixels with a seed derived from (seed, patient, phase, lesion, condition); boxes are clipped to the image, and a box that becomes invalid is logged and
counts as a missed lesion (Dice 0), not dropped. Tumor-size bins are predeclared (`<10`, `10-50`, `>=50` mL).

Outputs in `results/medsam2/<run>/`: `volume_metrics.csv` (Dice, IoU, volumes, runtime, optional HD95), `lesion_metrics.jsonl`, `prompts.jsonl` (every box, units, seed),
`patient_summary.csv`, `summary.csv` and `summary_by_size.csv` (per-patient means, then mean/median/std and a seeded bootstrap 95% CI over patients), native-space masks
(`masks/`), overlays, `config_snapshot.json` (config, versions, git commit). Runs resume; a run directory refuses a different configuration.
**Test guard:** a full `--split test` run registers its configuration in `results/medsam2/test_registry.json`; later test runs with a changed window, prompt policy or model are
refused unless `--allow-test-config-change` is given. Debug runs (`--limit`, `--patients`) do not register. Develop on `val`.

## Verification status of the MedSAM2 pipeline
- Offline unit tests (66): prompt boxes (empty, border-touching), perturbation reproducibility/clipping/invalid handling, lesion components, metrics with known answers, native-space restoration, split disjointness, test-split guard, checkpoint refusal.
- Runner orchestration is tested with a stub predictor defined only in the tests (never used for results).
- The real pinned MedSAM2 code and checkpoint (SHA-256 verified) were run on CPU on a *synthetic* volume to check loading, box prompting, forward/reverse propagation and native-grid output. Its Dice is meaningless and is not a result.
- Afterwards the pipeline was run on the real WAW-TACE volumes on GPU (validation development runs, then the frozen test runs reported below).

### z-extent modes and the CUDA extension
`--z-mode unbounded` (default) propagates the key-slice box through the whole volume, as the upstream scripts do. `--z-mode gt_extent` also gives the lesion's
ground-truth z range, which bounds the propagation itself (`max_frame_num_to_track`), i.e. the oracle prompt is a 3D extent. Both modes are declared up front and
reported separately (run directories `<split>_<mode>`); the in-plane box and key slice are identical in both. `volume_metrics.csv` has `diag_*` columns
(prediction volume outside the GT z range, Dice inside it): these use ground truth for analysis only and are never fed back into predictions.
If a run prints `undefined symbol ... _C.so` and "Skipping the post-processing step", the compiled extension does not match the installed torch and small-hole filling is skipped.
Rebuild it (`cd MedSAM2 && rm -f sam2/_C.so && pip install --no-build-isolation -e .`, needs a CUDA toolkit matching torch's CUDA version). Whichever way, the state is recorded
in `config_snapshot.json` (`sam2_cuda_extension`); use one state for every reported run.

### Known deviation: sam2 compiled extension not built
The lab server has no `nvcc`, so MedSAM2's optional `sam2._C` extension is not built and the predictor skips its small-hole filling post-processing (`fill_hole_area=8` on the
low-resolution masks, a few pixels). Every reported run, validation and test, uses this same state, recorded as `sam2_cuda_extension` in each `config_snapshot.json`. Report it in the methods.

## Analysis plan for the frozen MedSAM2 baseline (written before any test result existed)
Decided after the validation run (`val`, 14 patients) and before touching `test`:
- **Headline protocol:** `--z-mode unbounded` (one GT-derived box on the lesion's key slice, propagated through the volume; least ground-truth information). **Secondary / sensitivity:**
  `--z-mode gt_extent` (adds the GT z range to bound propagation). Both are reported; neither is chosen from test results. No other protocol, window, post-processing or condition will be added.
- **Conditions:** exact, mild, strong (config.PROMPT_CONDITIONS). Mild is the preregistered "small localization error" condition; strong is the "large error" condition.
- **Units and aggregation:** per-volume metrics (Dice, IoU, HD95), then per-patient means, then mean / median / std and a seeded bootstrap 95% CI over patients. Test n = 14 patients, so intervals are wide.
- **Outliers stay in.** Failures (for example a very large, nearly isodense tumor where the tracker drifts onto the whole liver, as seen on val patient 8) are reported, not excluded.
- **Size analysis:** predeclared bins <10, 10-50, >=50 mL. Test has 2 / 5 / 7 patients per bin, so the small bin is descriptive only; lesion-level results (more observations, not independent) are reported separately.
- **Primary vs secondary set:** headline numbers use the 14 primary test patients only. The 12-patient secondary set (relabelled or resampled masks, 1 / 2 / 9 per size bin) is reported separately.
- **What val showed (development only):** mean exact Dice 0.810 (unbounded) and 0.820 (gt_extent); strong perturbation is much worse (0.544 / 0.604); patient 8 (499 mL) over-segmented 2.5 to 3 times; patient 59 under-segmented (volume ratio 0.37).
- **Known deviation:** sam2 compiled extension not built (see above), identical for all runs.

## Results: MedSAM2 oracle-localization prompted baseline (frozen run, 2026-10-19)
**These are prompted results: each box is derived from the ground-truth mask. They are not fully automatic.** Run from commit `464a1cc16cffaebf592c2493f9025e7d893649dc`, config fingerprint
`4766dae89ab50f63` (identical for all four runs), seed 42, CUDA, python 3.12.15, torch 2.5.1+cu124, numpy 2.5.2, SimpleITK 2.5.6, MedSAM2 pinned at `332f30d` with the pinned `MedSAM2_latest.pt`
(`sam2._C` extension not built, see above). Tables and per-volume CSVs: `reports/medsam2/<split>-<z mode>/` (no scans or masks). Commands:
```bash
python run_medsam2.py --split test      --device cuda --hd95 --z-mode unbounded   # headline
python run_medsam2.py --split test      --device cuda --hd95 --z-mode gt_extent   # sensitivity
python run_medsam2.py --split secondary --device cuda --hd95 --z-mode unbounded
python run_medsam2.py --split secondary --device cuda --hd95 --z-mode gt_extent
```
**Primary test set, 14 patients, mean per-patient Dice [bootstrap 95% CI over patients]** (0 invalid prompts in any run):

| condition | unbounded (headline) | gt_extent (sensitivity) |
|---|---|---|
| exact box | 0.858 [0.832, 0.884] | 0.862 [0.835, 0.887] |
| mild perturbation | 0.806 [0.722, 0.865] | 0.833 [0.789, 0.872] |
| strong perturbation | 0.540 [0.397, 0.670] | 0.596 [0.491, 0.697] |

Mean IoU exact / mild / strong: 0.755 / 0.693 / 0.413 (unbounded), 0.761 / 0.722 / 0.454 (gt_extent). Mean HD95 (mm): 6.1 / 8.1 / 34.9 (unbounded), 5.3 / 6.1 / 17.7 (gt_extent).
Median Dice (exact): 0.861 / 0.871. Realised boxes vs the exact box: mild mean IoU 0.60 (min 0.30), strong mean IoU 0.33 (min 0.07); none were clipped or invalid.
Runtime per volume per condition: median 2.1 s (unbounded), 0.8 s (gt_extent).

**By tumor size (exact box, patient level; bins <10 / 10-50 / >=50 mL contain 2 / 5 / 7 test patients, so descriptive only):** unbounded 0.810 / 0.892 / 0.848; gt_extent 0.810 / 0.901 / 0.849.
Under perturbation the smallest tumors are the most fragile: mild 0.524 (unbounded) and 0.681 (gt_extent), strong 0.201 and 0.414 for the two <10 mL patients.
**Lesion level (32 lesions in 14 patients; lesions of a patient are not independent):** mean Dice exact 0.779 (unbounded) / 0.807 (gt_extent). For the 16 lesions under 10 mL: exact 0.717 / 0.773, mild 0.583 / 0.628,
strong 0.214 / 0.291; the 10-50 mL and >=50 mL lesions score 0.84 with exact boxes.

**Secondary set, 12 patients (relabelled or resampled masks, reported separately):** unbounded exact 0.737 [0.598, 0.841], mild 0.737, strong 0.647; gt_extent exact 0.801 [0.749, 0.853], mild 0.800, strong 0.700.
The unbounded mean is pulled down by patient 84 (17.8 mL lesion, Dice 0.05, prediction 37 times the reference volume, 620 mL outside the lesion's z range); bounding the z range gives 0.66 for that patient.

**Validation (development only):** exact 0.810 (unbounded) and 0.820 (gt_extent); the 499 mL tumor of patient 8 was over-segmented 2.5 to 3 times (the tracker drifted onto the whole liver away from the key slice).

**Reading these numbers**
- With exact boxes MedSAM2 reaches about 0.86 Dice on the test patients; this is the reference EoMT would have to approach, and it is only reachable because the box contains privileged localization information.
- A moderate localization error (mild) costs about 0.03 to 0.05 Dice; a large one (strong) costs about 0.26 to 0.32. For the optional EoMT-to-MedSAM2 hybrid, box quality is the main lever.
- Giving the lesion's z range matters little with exact boxes (+0.004) but helps when boxes are poor and prevents rare whole-organ drift (val patient 8, secondary patient 84); it is more privileged information than a single box.
- Limits: only 14 test patients (wide intervals); 2 patients below 10 mL; one random perturbation draw per lesion and condition (variability across draws is not quantified); mask phase labels are verified by grid geometry only, and 25 of the 96 primary CTs share their grid with another phase;
  the secondary set uses transferred or relabelled masks; the compiled `sam2._C` extension was not available; all numbers use a single global liver window (-140 to 260 HU) instead of upstream's per-lesion windows.
- Nothing was tuned on the test set: the protocol, conditions, window and post-processing were fixed in `464a1cc` (see "Analysis plan") before the test runs.


## EoMT fine-tuning (automatic model, no prompts)
**Setup, in its own env** (EoMT pins torch 2.7.0, lightning 2.5.1, transformers 4.56.1, python 3.13.2 in its README; the MedSAM2 env needs numpy>=2 and torch 2.5.1):
```bash
python fetch_eomt.py                       # clones EoMT at the pinned commit aa017c3 (MIT) and downloads + SHA-256-verifies the ADE20K EoMT-L checkpoint (1.26 GB)
conda create -n eomt python==3.13.2 -y && conda activate eomt
pip install -r EoMT/requirements.txt
pip install SimpleITK pandas scipy pytest requests
python -m pytest -q tests                  # eomt_data / eval_eomt tests run here
```
**Design (decided before any EoMT training run; from reading the pinned EoMT code):**
- One training sample = one axial slice: the same windowed uint8 slice MedSAM2 sees (gray copied to RGB, 512x512 native = EoMT's ADE20K semantic size, no resizing).
- Two classes, background (0) and tumor (1). Every slice gets a background mask plus a tumor mask when tumor is present. EoMT's transforms never finish on an image with no mask, and its semantic read-out is an argmax over classes, so a single tumor class would label every pixel tumor.
- Each epoch uses every tumor slice plus a seeded random sample of tumor-free slices (`neg_per_pos` = 1.0 per tumor slice, redrawn every epoch). No horizontal flip, no colour jitter; EoMT's scale jitter + random crop are kept.
- Initialisation (primary): the ADE20K-pretrained EoMT-L checkpoint with a fresh 2-class head (`--init ade20k`). `--init dinov2` (DINOv2 backbone only, random heads) is available as an ablation.
- Training subsets are the nested TRAIN subsets of the frozen split (1, 2, 5, 10, 20, all = 68 patients); validation patients are for monitoring and checkpoint selection only; test patients are never read by training.
- Weights are saved as plain state dicts every `--ckpt-every` steps (EoMT's own checkpoints would embed the network object). Logging is wandb in offline mode (no account needed).
- Checkpoints are chosen by mean per-patient 3D Dice on the VALIDATION patients (`eval_eomt.py --select`), not by EoMT's slice-level mIoU. The test split only runs with the checkpoint recorded by that selection; `--weights` is refused on test.
- Inference runs on every slice with no prompt and takes EoMT's own semantic read-out (argmax over the two classes at the last block); slices are stacked into a 3D mask, restored to native geometry and scored with `metrics.py` (same CSV columns as the MedSAM2 runs).
```bash
python eomt_data.py --n-patients 5                                 # slice counts for a subset (tumor slices vs tumor-free), no training
python train_eomt.py --n-patients 5 --steps 6000 --dry-run         # shows the exact EoMT config that would run
python train_eomt.py --n-patients 5 --steps 6000 --compile --val-every 1000 --ckpt-every 250 --run-name demo
python eval_eomt.py --run-dir results/eomt/demo --select --prune   # score every checkpoint on VALIDATION, keep only the best weights
python eval_eomt.py --run-dir results/eomt/demo --split test --hd95
python eval_eomt.py --run-dir results/eomt/demo --split train --patients 125 --weights results/eomt/demo/weights/step6000.pt   # sanity check only, never a result
python run_eomt_sweep.py --dry-run                                 # the full sweep below: list the jobs
python run_eomt_sweep.py --gpus 0 1                                # run it (one job per GPU at a time; finished jobs are skipped)
python analyze_eomt.py --out-dir figures                           # learning curve, size bins, per-patient table
```
`--steps` has no default on purpose. `--order-seed k` (k > 0) draws an extra random ordering of the TRAIN patients instead of the frozen nested subsets.

### Protocol actually used (fixed on validation patients, before any EoMT test evaluation)
- **Pilot on validation only** (largest and smallest subset, 6,000 steps, checkpoints every 500): with all 68 patients validation Dice rose from 0.59 (step 500) to a plateau of
  0.63 to 0.66 from step 2,000 (best 0.663 at step 4,500, 0.635 at step 6,000), so 6,000 steps was kept for every size. Settings were not tuned beyond that.
- **Settings identical for all sizes:** ADE20K-pretrained EoMT-L (100 queries, fresh 2-class head), 6,000 steps, learning rate 1e-4 (EoMT's default), batch 8, 1:1 tumor-free:tumor slice ratio,
  mixed precision (fp16), `torch.compile`, seed 42, annealing and warm-up schedules scaled to the number of steps, checkpoints every 250 steps, validation monitoring every 1,000 steps.
  Runs: nested sizes 1, 2, 5, 10, 20, all (68); extra random orderings 1 and 2 for sizes 1 and 2 only (`--order-seed 1, 2`) to show how much a tiny subset depends on which patients were drawn.
  Software on the lab server: torch 2.7.0+cu126, 3x RTX 5000 Ada (two used for the sweep).
- **Checkpoint selection:** the checkpoint with the highest mean per-patient 3D Dice on the 14 validation patients (earlier step on ties); the other weights were deleted (`--prune`).
  Test used only that checkpoint, once per run; the 10 runs were evaluated once and nothing was changed afterwards.
- **A check that the 1-patient failure is not a pipeline bug:** the 1-patient model scored Dice 0.976 on its own training patient (predicted 25.8 mL vs 25.9 mL true, 0 false-positive slices) while scoring about 0.003 on validation patients,
  where it labelled most slices as tumor (2,000 to 4,000 mL predicted vs 94 mL true). Training, inference, geometry restoration and metrics agree; the failure is generalization from one patient.

### Results: EoMT learning curve on the primary test set (14 patients, test 3D Dice, per-patient mean)
Bootstrap 95% CI over patients. Sizes 1 and 2 are the mean over the 3 orderings (each patient's Dice averaged over orderings first); the min to max of the per-ordering means is shown. Larger sizes have one ordering.

| training patients | EoMT automatic Dice [95% CI] | per-ordering min to max |
|---|---|---|
| 1 | 0.188 [0.117, 0.270] | 0.068 to 0.268 |
| 2 | 0.311 [0.217, 0.405] | 0.256 to 0.353 |
| 5 | 0.366 [0.226, 0.510] | single ordering |
| 10 | 0.486 [0.351, 0.619] | single ordering |
| 20 | 0.553 [0.431, 0.656] | single ordering |
| 68 (all) | 0.654 [0.543, 0.751] | single ordering |

MedSAM2 reference on the same 14 test patients (oracle boxes, unbounded): exact 0.858 [0.832, 0.884], mild 0.806 [0.722, 0.865], strong 0.540 [0.397, 0.670]. Figure: `figures/fig_learning_curve.png`;
tables: `figures/eomt_learning_curve.csv`, `figures/eomt_by_size_bin.csv`, `figures/eomt_vs_medsam2_per_patient.csv`. Validation best Dice per size (frozen ordering) was 0.07 / 0.28 / 0.32 / 0.42 / 0.54 / 0.66 for 1 / 2 / 5 / 10 / 20 / 68 patients.

**Reading these numbers**
- With all 68 training patients, fully automatic EoMT (0.65) stays below MedSAM2 with exact boxes (0.86) and below the mild-perturbation reference (0.81); it is above the strong-perturbation reference (0.54) from about 20 patients on.
- The curve is still rising at 68 patients, so these data do not show where, or whether, EoMT would reach the exact-box reference; this is not extrapolated.
- Intervals are wide (14 test patients) and neighbouring sizes overlap; only the broad trend and the 1-patient vs 68-patient contrast are firm. Sizes 5 to 68 have a single ordering and a single seed, so their variability from patient choice is not measured.
- By tumor size, the 68-patient model scores 0.72 (>=50 mL), 0.67 (10 to 50 mL) and 0.39 (<10 mL; 2 test patients, descriptive only).
- The comparison is not like for like: MedSAM2 receives privileged ground-truth localization, EoMT is fully automatic.

**Limitations to report:** checkpoints were saved every 250 steps and for sizes 1, 2 and 5 the validation-selected checkpoint is usually the first one (step 250), so the true early peak of the small-subset runs is probably missed and their results are slightly underestimated;
one training seed per run; the validation set (14 patients) is small and used for checkpoint selection, so validation numbers are optimistic and are not reported as results; the secondary set was not evaluated with EoMT.

**Verification status:** unit tests cover the data module against EoMT's real classes, the sampler, nested subsets and extra orderings, evaluation, selection and the test guard. The pinned ADE20K EoMT-L checkpoint is SHA-256-verified. Real training and evaluation ran on the lab server with GPU and `torch.compile`
(a 300-step debug run, the validation pilot, and the sweep above). `--split train` exists only for the sanity check above and writes to `eval_train_debug`.

## Further step (extension, not part of the results above): more training patients from CT archives 3/4 and 4/4
**Status: done (archives 3/4 and 4/4 downloaded, preprocessed, EoMT trained at 100 and 179 patients, tested once).** Everything above uses CT archives 1/4 and 2/4 only. The masks file contains 120 annotated cases whose CT is in archives 3/4 and 4/4
(logged by `manifest`), which could roughly double the training data. The EoMT learning curve was still rising at 68 patients, so this extension asks whether more labeled data closes the gap to MedSAM2.
It is reported as an additional step and never merged into the numbers above.

**Rules (written before any run):**
- The frozen validation and test patients do not change and stay out of training. New patients are appended to TRAIN only, after the existing 68, so sizes 1 to 68 keep exactly the same patients, and the finished runs and the MedSAM2 baseline stay valid.
- The frozen `manifests/` are never rewritten: the extension writes `manifests_ext/` (inventory, splits). `process_data.py splits --extend-from` asserts that val/test and every existing nested subset are unchanged. In the extended split, `all` means every train patient and the old `all` is the key `68`.
- New sizes (`config.EXT_TRAIN_SUBSET_SIZES`: 100 and all) use identical settings (6,000 steps, lr 1e-4, 1:1 ratio, seed 42, checkpoint selection on the same validation patients). If validation Dice of the largest run is still rising at step 6,000,
  the step budget for the new sizes is revisited on validation only and recorded before any new test evaluation. Run names start with `ext_`.
- The same strict matching, exclusions, HU audit and window are applied to the new patients.
- **Observed so far:** all four archives give 210 primary patients (114 new), 12 secondary (unchanged) and 11 excluded. Preprocessing: 207 of 210 volumes pass the HU audit; patients 325, 452 and 524 (all new) fail the range check (maximum 5,497 to 7,651 HU) and are dropped from the extension, the audit rule being kept as written. The frozen validation and test patients, and the first 68 train patients, are unchanged.

```bash
python download_data.py --files ct_scans_3_4_wawtace_09_05_24.zip ct_scans_4_4_wawtace_09_05_24.zip --dry-run   # confirm the names, sizes and free disk (about 20 GB) first
python download_data.py --files ct_scans_3_4_wawtace_09_05_24.zip ct_scans_4_4_wawtace_09_05_24.zip
python process_data.py manifest   --extension --out-dir manifests_ext        # all four archives -> manifests_ext/inventory.csv
python process_data.py preprocess --eval-set primary --out-dir manifests_ext # caches only new cases; existing valid caches are reused
python process_data.py splits     --extend-from manifests/splits.json --audit-csv manifests_ext/preprocess_audit.csv --out-dir manifests_ext   # after preprocessing: drops audit failures
python run_eomt_sweep.py --sizes 100 all --manifest-dir manifests_ext --prefix ext --dry-run
python run_eomt_sweep.py --sizes 100 all --manifest-dir manifests_ext --prefix ext --gpus 0 1
```
After the runs finish, evaluate them on test with `eval_eomt.py --split test` (once each, validation-chosen checkpoint) and add the new sizes to the learning curve; the 68-patient point is the existing `sweep_nall` run.

### Extension results (test split, 14 patients, same protocol, run once each)
Validation-chosen checkpoints: `ext_n100` step 4,000 (validation Dice 0.683), `ext_nall` step 4,500 (0.700); the main sweep's 68-patient run had 0.656. Validation curves of both extension runs plateau from about step 1,250 (about 0.63 to 0.70, checkpoint-to-checkpoint noise about 0.03) with no trend up to step 6,000, so the 6,000-step budget was kept.
The extended TRAIN set has 179 patients (68 original + 111 new; 3 new patients failed the HU audit, see above): 40,825 slices, 7,150 with tumor. Validation and test patients are the same 14 + 14 as before.

| training patients | EoMT automatic test Dice [95% CI] |
|---|---|
| 68 (main sweep) | 0.654 [0.543, 0.751] |
| 100 | 0.667 [0.560, 0.756] |
| 179 | **0.686 [0.586, 0.769]** |

By tumor size for the 179-patient model: 0.72 (>=50 mL), 0.72 (10 to 50 mL), 0.49 (<10 mL, 2 patients; descriptive only). Figure: `figures/fig_learning_curve.png` (extension points right of the dotted line).
Paired per-patient differences on the same 14 test patients (bootstrap 95% CI of the mean difference): 179 vs 68 patients **+0.033 [0.000, 0.070]** (better in 9 of 14); 179-patient EoMT vs MedSAM2 exact **-0.172 [-0.269, -0.097]** (EoMT better in 1 of 14), vs mild **-0.119 [-0.216, -0.043]** (2 of 14), vs strong **+0.146 [+0.039, +0.257]** (8 of 14).

**Reading the extension**
- Nearly tripling the training data (68 to 179 patients) raised test Dice by only about 0.03, and the interval of the paired difference just touches zero. The curve is visibly flattening after about 68 patients; it does not approach the MedSAM2 exact-box (0.86) or mild-box (0.81) references.
- Fully automatic EoMT with 179 patients is clearly below prompted MedSAM2 with exact or mild boxes on these patients, and clearly above MedSAM2 with strongly perturbed boxes.
- Limits: one training seed per size and one ordering for sizes 5 to 179 (the 68, 100 and 179 differences are of the size of the seed-to-seed variation we saw, about 0.02 on validation); 14 test patients; the new patients are somewhat more often arterial phase (66 of 114 new before the audit drops, vs 46 of the first 96), so the training mix differs slightly from the first 68; the extension was decided after seeing that the first curve was still rising, so it is reported as an additional step.

**Process note (for honesty in the report):** the first `ext_nall` run was discarded and retrained because its non-selected checkpoints were found missing and the validation-selection record could not be reconstructed (cause unknown; disk was near full). No test evaluation had been run on that model. A guard was added so `--select` cannot overwrite an existing selection with fewer checkpoints. The retrained run's logs are in `results/eomt/sweep_logs/` (not committed).

## Error analysis: why fully automatic EoMT stays below oracle-box MedSAM2 (diagnostic, 179-patient model, test split)
`analyze_errors.py` explains a finished run with ground truth; nothing was tuned on it. Commands (outputs `patient_errors.csv` and `lesion_errors.csv`, copied to `figures/errors_ext_nall/`; every number below was re-checked against these two files):
```bash
python analyze_errors.py --run-dir results/eomt/ext_nall --out-dir figures/errors_ext_nall
```
Definitions: a true lesion is a 26-connected component of the union mask; it counts as detected if at least 10% of its voxels are predicted; a false-positive component is a predicted 3D component that touches no true tumor;
`dice_in_lesion_boxes` keeps the prediction only inside a 3D box around each true lesion padded by 2 slices and 5 pixels (this gives EoMT localization information of the kind MedSAM2 gets from its box, to separate localization from boundary quality; it uses ground truth and is not a result).

Means over the 14 test patients: EoMT Dice **0.686**; **0.769** inside the padded lesion boxes; MedSAM2 with exact boxes 0.858 (same patients). Precision 0.726, recall 0.733.
- About 0.08 of the 0.17 gap is predictions outside the lesions: 397 false-positive components in total (about 115 mL; one patient has 267 tiny ones).
- About 0.09 is missing or incomplete tumor inside the lesion regions, roughly half of it from patient 83 (681 mL, 5 lesions; recall 0.12 with precision 0.91, EoMT segmented only part of the tumor; MedSAM2 exact scored 0.86). Without patient 83 the in-region gap is about 0.05 and the outside-lesion part, about 0.09, dominates.
- 30 true lesions, 25 detected (83%). Lesions under 10 mL (15): detected 73%, on average 33% of their voxels predicted, Dice 0.38 inside their own box. Lesions 10 to 50 mL (7): all detected, 68% predicted, Dice 0.73. Lesions of 50 mL or more (8): 88% detected, 64% predicted, Dice 0.71.
- Where EoMT localizes well it matches MedSAM2 (for example patients 81, 41, 193: 0.88 / 0.82 / 0.81 vs 0.89 / 0.81 / 0.83).

Per test patient (from `figures/errors_ext_nall/patient_errors.csv`; Dice = EoMT 3D Dice, box = Dice with the prediction kept inside padded lesion boxes, MS2 = MedSAM2 exact box; lesions detected / true; FP = false-positive components and their volume):

| patient | phase | tumor mL | Dice | box | MS2 | precision | recall | lesions found | FP comps (mL) |
|---|---|---|---|---|---|---|---|---|---|
| 5 | portal | 39 | 0.80 | 0.85 | 0.96 | 0.66 | 1.00 | 1/1 | 7 (4.3) |
| 33 | arterial | 41 | 0.66 | 0.70 | 0.87 | 0.83 | 0.54 | 4/5 | 7 (4.0) |
| 36 | arterial | 270 | 0.71 | 0.72 | 0.79 | 0.86 | 0.60 | 2/2 | 11 (7.7) |
| 39 | arterial | 8.9 | 0.49 | 0.73 | 0.77 | 0.38 | 0.68 | 2/3 | 7 (3.4) |
| 41 | delayed | 89 | 0.82 | 0.83 | 0.81 | 0.95 | 0.72 | 1/1 | 4 (2.1) |
| 43 | portal | 330 | 0.79 | 0.84 | 0.89 | 0.81 | 0.76 | 2/2 | 10 (37.2) |
| 54 | portal | 35 | 0.62 | 0.72 | 0.83 | 0.67 | 0.58 | 2/3 | 11 (10.1) |
| 61 | arterial | 1.4 | 0.48 | 0.75 | 0.85 | 0.33 | 0.86 | 1/1 | 6 (1.9) |
| 62 | arterial | 79 | 0.82 | 0.91 | 0.88 | 0.73 | 0.93 | 1/1 | 267 (18.2) |
| 81 | arterial | 73 | 0.88 | 0.91 | 0.89 | 0.89 | 0.87 | 1/1 | 13 (4.2) |
| 83 | arterial | 681 | 0.21 | 0.21 | 0.86 | 0.91 | 0.12 | 4/5 | 15 (6.5) |
| 93 | portal | 15 | 0.70 | 0.87 | 0.88 | 0.64 | 0.77 | 2/2 | 13 (6.5) |
| 134 | delayed | 37 | 0.83 | 0.89 | 0.93 | 0.74 | 0.95 | 1/2 | 18 (5.4) |
| 193 | arterial | 52 | 0.81 | 0.84 | 0.83 | 0.76 | 0.87 | 1/1 | 8 (3.2) |
| mean | | | 0.686 | 0.769 | 0.858 | 0.726 | 0.733 | 25/30 | 397 (114.7) |

Without patient 83 the means are 0.723 (EoMT), 0.812 (inside boxes) and 0.859 (MedSAM2): the outside-lesion part of the gap is about 0.09 and the in-region part about 0.05. Patient 83's EoMT Dice here is 0.21 (the value 0.08 elsewhere in this README is the same mask after the 10 mL filter of the hybrid analysis). Patients 39 and 61 (tumors of 8.9 and 1.4 mL) have low precision (0.38, 0.33): most of what EoMT draws on them is outside the tumor, and in the hybrid they are lost entirely (see the hybrid section).

**Reading it:** an oracle box gives MedSAM2 the position and extent of each lesion; EoMT must find them from single slices. Spurious fragments and missed extent (huge or very small tumors) explain most of the gap; mask quality inside a localized lesion is closer to MedSAM2 than the headline Dice suggests.
This describes one model on 14 patients and is not a causal test: why EoMT misses the large tumor of patient 83 (low contrast, infiltrative growth) was not investigated, and the padded-box Dice depends on the padding chosen.
The same analysis for the 68-patient model was not run (its test masks were no longer on the server). Candidate follow-ups, not done: a minimum-component-size post-processing rule chosen on validation patients only and reported as a separate variant (the main protocol applies no post-processing), and the EoMT-to-MedSAM2 hybrid.

## Hybrid: EoMT proposes, MedSAM2 segments (fully automatic; run once on validation and once on test)
`run_hybrid.py` replaces the oracle boxes of the MedSAM2 baseline with boxes derived from EoMT's own predictions, using the best EoMT model (`ext_nall`, 179 training patients, validation-chosen step 4,500). Ground truth is used only for scoring.

**Method**
1. EoMT's 3D mask (saved by `eval_eomt.py`, so the two conda envs stay separate) is split into 26-connected components; each is a proposal.
2. Per proposal the oracle prompt rule is applied: key slice = slice of largest area, box = tight in-plane extent there, no perturbation.
3. MedSAM2 propagates each box through the whole volume (unbounded; no ground-truth z range), keeps the largest 3D component (as in the baseline), and the per-proposal masks are united.
4. Components smaller than a minimum volume are dropped before prompting. The threshold is chosen from the grid declared in `config.HYBRID` (0, 1, 2, 5, 10 mL) by mean validation 3D Dice of the hybrid only (ties: smaller); `--split test` refuses to start until `selection.json` exists. Each proposal is segmented once and the unions are formed per threshold, so the whole grid costs one pass. For every threshold the EoMT mask filtered in the same way is scored too (`eomt_min<t>ml`), to separate the effect of the filter from the effect of MedSAM2's redrawing.

```bash
python eval_eomt.py --run-dir results/eomt/ext_nall --split val                     # eomt env: validation masks (test masks exist from the test evaluation)
python run_hybrid.py --eomt-run results/eomt/ext_nall --split val --device cuda     # medsam2 env: scores the grid, writes selection.json
python run_hybrid.py --eomt-run results/eomt/ext_nall --split test --device cuda    # selected threshold (headline) and the whole grid
```
Outputs in `results/hybrid/ext_nall/` (not committed): `{val,test}_volume_metrics.csv`, `*_summary.csv`, `*_proposals.csv` (per proposal: volume, box, fraction inside ground truth, MedSAM2 volume), `test_paired_differences.csv`, `test_masks/` (selected threshold), `selection.json`. Runtime per patient was small (the last test patient, with 9 proposals, took 10 s).

### Results (14 test patients, per-patient mean 3D Dice, bootstrap 95% CI over patients)
Threshold chosen on the 14 validation patients: **10 mL** (validation hybrid Dice: 0 mL 0.273, 1 mL 0.456, 2 mL 0.592, 5 mL 0.638, 10 mL 0.686; the validation Dice of EoMT alone is 0.700, a best-of-24-checkpoints number). 10 mL is the last point of the declared grid, so the best threshold may lie beyond it; it was not extended after seeing the results.

| minimum proposal volume | hybrid (test) | EoMT mask with the same filter (test) |
|---|---|---|
| 0 mL (no filter) | 0.181 [0.087, 0.307] | 0.686 [0.586, 0.769] (EoMT as evaluated before) |
| 1 mL | 0.500 [0.342, 0.658] | 0.721 [0.618, 0.801] |
| 2 mL | 0.589 [0.420, 0.738] | 0.686 [0.533, 0.804] |
| 5 mL | 0.641 [0.490, 0.764] | 0.689 [0.532, 0.808] |
| **10 mL (selected on validation)** | **0.630 [0.458, 0.766]** | 0.637 [0.454, 0.794] |

Paired per-patient differences at the selected threshold (mean, 95% CI): hybrid minus EoMT alone **-0.056** [-0.190, 0.071]; hybrid minus EoMT with the same filter **-0.007** [-0.109, 0.104]; hybrid minus MedSAM2 oracle exact box **-0.228** [-0.394, -0.102]; minus oracle mild box -0.176 [-0.295, -0.083]; minus oracle strong box **+0.090** [-0.054, 0.229].
So the hybrid did not beat EoMT alone, is clearly below MedSAM2 with exact or mild boxes, and is not distinguishable from MedSAM2 with strongly perturbed boxes. The test-set EoMT-with-filter numbers (for example 0.721 at 1 mL) were not used to select anything.

Per patient at 10 mL (EoMT mask with the same filter vs hybrid): p5 0.83/0.88, p33 0.55/0.53, p36 0.70/0.63, p39 0.00/0.00, p41 0.83/0.80, p43 0.80/**0.36**, p54 0.73/0.75, p61 0.00/0.00, p62 0.91/0.88, p81 0.91/0.88, p83 0.08/**0.61**, p93 0.85/0.84, p134 0.89/0.92, p193 0.84/0.74.
Relative to the same-filter EoMT and from these (rounded) values, patient 83 gains +0.53 and patient 43 loses 0.44; the other 12 patients differ by -0.10 to +0.05 and by about -0.016 on average, so where EoMT already finds a tumor, redrawing with MedSAM2 did not help.

### Why (proposal-level diagnostic, test split; ground truth used only to describe, nothing tuned)
| proposals | n | EoMT volume | MedSAM2 volume | mean fraction of MedSAM2 mask inside ground truth |
|---|---|---|---|---|
| touch no tumor (false) | 397 | 115 mL | **173,487 mL** | 0.06 |
| touch a tumor | 61 | 970 mL | 2,703 mL | 0.85 |

- MedSAM2 always draws something for a box and, with unbounded propagation, carries it through the volume. A box on a false alarm therefore becomes a mask about 1,500 times larger than EoMT's own fragment. This is why the unfiltered hybrid scores 0.18.
- At 10 mL or more only 14 proposals remain: 13 touch a tumor (EoMT 68 mL on average, MedSAM2 92 mL, 90% inside the ground truth) and 1 does not (EoMT 25 mL, MedSAM2 1,512 mL, 22% inside). Checked in `test_proposals.csv`: that false proposal belongs to patient 43, whose Dice falls from 0.79 (EoMT alone) to 0.36 in the hybrid. Patient 83 has a 15.7 mL proposal that MedSAM2 expands to 327 mL (95% inside the tumor).
- The filter removes nearly all false proposals but also small real tumors: about half of the true lesions are below 10 mL (slide-6 analysis). The two test patients whose whole tumor volume is below 10 mL (patient 61, 1.4 mL; patient 39, 8.9 mL) end at 0.00 in the hybrid, although EoMT alone scores 0.48 and 0.49 on them (MedSAM2 with exact boxes 0.85 and 0.77). In the case figure for patient 39 the hybrid mask is empty on both displayed slices, consistent with every proposal falling below the threshold (not checked in the proposal log). Against unfiltered EoMT this is the hybrid's largest loss (patient 39: -0.49; patient 43: 0.79 to 0.36, -0.43) and it is a filter effect, not a MedSAM2 effect.
- Where it helps: patient 83 (a 681 mL tumor of which EoMT found only part): MedSAM2 expanded EoMT's partial box to much of the tumor (EoMT alone 0.21, EoMT after the 10 mL filter 0.08, hybrid 0.61). This is the benefit a hybrid is meant to give, but one patient out of 14.

### Limits and honesty notes
- One EoMT model, one box rule, one test run with the validation-chosen threshold; 14 test patients (wide intervals, most differences above include zero); the grid's best value lies at its upper edge.
- The hybrid cannot recover lesions EoMT misses entirely, and MedSAM2 cannot reject a wrong box, so false proposals are not a tuning detail but the main failure mode.
- Not tried (would be new variants, to be chosen on validation only and reported as added after seeing the test result): bounding each propagation by the z range of its EoMT component; rejecting a MedSAM2 mask that is much larger than its EoMT component; a proposal confidence from EoMT's class scores; larger thresholds.
- The real MedSAM2 propagation is not covered by the unit tests (they use a stub); the run itself was checked by the numbers above (for example the false/true proposal volumes).

## Report figures: failure and winning cases
`make_case_figures.py` draws the same test cases for MedSAM2 (exact box), EoMT and the hybrid. The cases are chosen by rule from the test Dice values: MedSAM2 (exact box) best and worst, EoMT best and worst, hybrid best and worst, hybrid gains most / loses most relative to EoMT. Each figure has the slice with the largest tumor and, if a model predicted at least 200 pixels outside the tumor on some slice, the slice with the largest false alarm. Images are for illustration only; nothing is tuned on them.
```bash
python make_case_figures.py --out-dir figures/cases      # medsam2 env, on the server (needs the CT cache); writes one PNG per case, overview.png (the largest-tumor slice of every chosen case on one page) and cases.csv
```
The earlier MedSAM2-only figures (`make_figures.py`: best / median / worst and prompt sensitivity) and per-patient multi-slice overlays (`results/medsam2/test_unbounded/overlays/`) are separate.

### Observations from the case figures (test split, single slices viewed by eye; illustration, not measurement)
`cases/cases.csv` (3D Dice, MedSAM2 exact / EoMT / hybrid): p5 portal 0.96 / 0.80 / 0.88 (MedSAM2 best); p39 arterial 0.77 / 0.49 / 0.00 (MedSAM2 worst, hybrid worst, hybrid loses most vs EoMT alone); p81 arterial 0.89 / 0.88 / 0.88 (EoMT best); p83 arterial 0.86 / 0.21 / 0.61 (EoMT worst, hybrid gains most); p134 delayed 0.93 / 0.83 / 0.92 (hybrid best). Union tumor volumes: p5 39 mL, p39 8.9 mL, p81 73 mL, p83 681 mL, p134 37 mL.
- **p39 (three small nodules, 8.9 mL in total):** MedSAM2 with exact boxes outlines all three; EoMT finds the two lower ones (the lower-left one only partly) and misses the small upper one, and on slice 33, far from the tumors, it marks a roughly round region next to the bowel (false alarm). The hybrid mask is empty on both shown slices. With a total tumor volume below the 10 mL threshold the validation-chosen filter leaves nothing to prompt.
- **p83 (681 mL tumor):** on its largest slice EoMT marks only a tiny spot (slice Dice 0.03), the hybrid fills the central part of the tumor but not its border (slice Dice 0.66), MedSAM2 with the exact box follows the border (0.94). On slice 171 the oracle and the hybrid masks both extend beyond the ground truth into liver tissue (slice Dice 0.71 and 0.61) while EoMT marks only part of the small lesion; the exact-box result is not perfect on this tumor either.
- **p5, p81, p134 (well-defined tumors of 37 to 73 mL):** all three models follow the tumor border closely on the shown slice (slice Dice 0.9 or higher for EoMT on p5, p81, p134; the lower 3D Dice of EoMT on p5, 0.80 against 0.96, comes from other slices that were not inspected).
- Summary for the report: the hybrid is useful where EoMT finds only part of a large tumor, harmful where the filter removes everything (small tumors) or MedSAM2 receives a false box, and indifferent where EoMT already segments the tumor well.

## Hybrid analysis figures and extra metrics (`analyze_hybrid.py`, `make_diagrams.py`)
```bash
python analyze_hybrid.py --hybrid-dir results/hybrid/ext_nall --out-dir figures   # needs only the hybrid CSVs and the committed MedSAM2 test CSV
python make_diagrams.py --out-dir figures                                          # fig_hybrid_pipeline.png (architecture of the hybrid)
```
Outputs: `figures/hybrid_threshold_table.csv`, `fig_hybrid_threshold.png` (Dice against the minimum proposal volume, validation and test, hybrid and same-filter EoMT, with the MedSAM2 exact-box reference), `fig_hybrid_proposals.png` (test proposals: EoMT component volume against the volume MedSAM2 draws, log-log), `hybrid_volume_agreement.csv`, `fig_hybrid_pipeline.png`. The colors of the two threshold lines were not run through the palette validator of the plotting guidelines (it needs node, which is not installed here); the lines also differ in marker shape.

**Threshold table (per-patient mean 3D Dice; hybrid / EoMT mask with the same filter)**

| min. proposal volume | validation | test | proposals used (test) | of which touch no tumor (test) |
|---|---|---|---|---|
| 0 mL | 0.273 / 0.700 | 0.181 / 0.686 | 458 | 397 |
| 1 mL | 0.456 / 0.719 | 0.500 / 0.721 | 62 | 31 |
| 2 mL | 0.592 / 0.730 | 0.589 / 0.686 | 35 | 7 |
| 5 mL | 0.638 / 0.730 | 0.641 / 0.689 | 22 | 2 |
| 10 mL | 0.686 / 0.738 | 0.630 / 0.637 | 14 | 1 |

New observations from it (not stated before):
- **The hybrid is below the same-filter EoMT at every threshold on validation too** (for example 0.686 against 0.738 at 10 mL), so its failure to beat EoMT is not a test-set accident. The two are close only on test at 10 mL (0.630 against 0.637); there both score 0.00 on the two smallest patients, whose proposals the filter removes.
- **The filter itself is validated on a set that cannot show its cost.** On validation the filter improves EoMT alone from 0.700 to 0.738 at 10 mL (the smallest validation patient has a tumor of 11.8 mL, none below 10 mL). On test it lowers EoMT alone from 0.686 to 0.637 because two test patients have tumors below 10 mL (1.4 and 8.9 mL). So a 10 mL minimum cannot be recommended from these data; the selection on validation was done as declared and is reported as is.
- At 10 mL the number of proposals falls from 458 to 14 on test, while 13 of the 14 remaining touch a tumor (see the proposal analysis above). Many false proposals end at about 2,000 mL of MedSAM2 mask in `fig_hybrid_proposals.png`; why they cap there was not investigated.
- In `fig_hybrid_proposals.png`, proposals that touch a tumor lie near the diagonal once larger than 10 mL (MedSAM2 volume close to EoMT's component); false proposals lie far above it.

**Tumor volume agreement (test, 14 patients; `hybrid_volume_agreement.csv`)**

| model | median absolute relative volume error | median signed relative error | Spearman, predicted vs true volume |
|---|---|---|---|
| MedSAM2, exact box | 0.12 | -0.09 | 0.98 |
| EoMT alone | 0.28 | +0.06 | 0.92 |
| hybrid (10 mL) | 0.40 | -0.22 | 0.94 |

The relative error is (predicted - true) / true volume per patient; Spearman is over the 14 patients. With 14 patients these are descriptive, and the volume of a patient with an empty hybrid mask counts as -100%.

**Metrics that can be reported besides Dice** (status in this repository):
- Already computed: IoU (all CSVs); predicted/true volume ratio and volume agreement (above); detection rate by lesion size, precision, recall and false-positive components (EoMT only, `analyze_errors.py`); number of proposals and false proposals (hybrid); Dice by tumor size bin (EoMT: `figures/eomt_by_size_bin.csv`; MedSAM2: `summary_by_size.csv`).
- Cheap to add: the same detection, precision, recall and false-component analysis for MedSAM2 and the hybrid (their test masks exist; needs the CT cache on the server); HD95 (implemented in `metrics.py`, never enabled: `--hd95` on `eval_eomt.py` and `run_medsam2.py`, and not yet in `run_hybrid.py`).
- Needs care: runtime (the `runtime_s` columns come from different jobs and the hybrid file shares one time per patient across thresholds, so they are not comparable as stored); GPU hours of training (server logs only).

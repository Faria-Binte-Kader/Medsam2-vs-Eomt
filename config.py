"""Project settings. Edit values here; paths can also be set via environment variables.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _p(env, default):
    return Path(os.environ.get(env, ROOT / default)).expanduser().resolve()


RAW_DIR = _p("WAWTACE_RAW_DIR", "data/raw")
EXTRACT_DIR = _p("WAWTACE_EXTRACT_DIR", "data/extracted")
CACHE_DIR = _p("WAWTACE_CACHE_DIR", "data/cache")
MODELS_DIR = _p("WAWTACE_MODELS_DIR", "checkpoints")
OUTPUT_DIR = _p("WAWTACE_OUTPUT_DIR", "results")
MANIFEST_DIR = _p("WAWTACE_MANIFEST_DIR", "manifests")
MEDSAM2_DIR = _p("MEDSAM2_DIR", "MedSAM2")
EOMT_DIR = _p("EOMT_DIR", "EoMT")

SEED = 42
DEVICE = "cuda"
BATCH_SIZE = 1

ZENODO_RECORD = "12741586"
CT_ARCHIVES = [
    "ct_scans_1_4_wawtace_09_05_24.zip",
    "ct_scans_2_4_wawtace_09_05_24.zip",
]
# Archives 3/4 and 4/4: used only to add TRAIN patients (extension).
CT_ARCHIVES_EXT = [
    "ct_scans_3_4_wawtace_09_05_24.zip",
    "ct_scans_4_4_wawtace_09_05_24.zip",
]
DEFAULT_FILES = [
    "ct_hcc_metadata_v2.csv",
    "tumor_masks_wawtace_v1_08_05_2024.zip",
    *CT_ARCHIVES,
]
DISK_MARGIN = 1.25
PHASES = {0: "native", 1: "arterial", 2: "portal", 3: "delayed"}

# Liver window (centre 60, width 400).
HU_WINDOW = (-140.0, 260.0)
MASK_INTERPOLATION = "nearest"
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
TRAIN_SUBSET_SIZES = [1, 2, 5, 10, 20, "all"]
EXT_MANIFEST_DIR = _p("WAWTACE_EXT_MANIFEST_DIR", "manifests_ext")
EXT_TRAIN_SUBSET_SIZES = [100, "all"]

MEDSAM2 = {
    "repo": "https://github.com/bowang-lab/MedSAM2",
    "commit": "332f30d420f1d1b08e2a79b3ae6a602458808383",
    "hf_repo": "wanglab/MedSAM2",
    "hf_revision": "e4a6f35edd7e091619cbc0750f462f1574e23955",
    "checkpoint": "MedSAM2_latest.pt",
    "size_bytes": 156040129,
    "sha256": "c92743b99f00d078bf32a3afcc38aaa9faf1c1692dffe3eaa7a90938c1991060",
    "model_cfg": "configs/sam2.1_hiera_t512.yaml",
    "input_size": 512,
}

# Box perturbations in in-plane pixels (seeded).
PROMPT_CONDITIONS = {
    "exact": dict(pad=0, translate=0, jitter=0),
    "mild": dict(pad=5, translate=3, jitter=2),
    "strong": dict(pad=15, translate=10, jitter=6),
}

# Secondary evaluation set: annotated cases that fail the strict primary checks (reported separately, never used for
# training or selection). Flags: label_remap = any nonzero mask value is tumor; resample = nearest-neighbour resample
# of the mask onto its own phase's CT grid (volume must stay within +-10 percent).
SECONDARY_RULES = {
    72: "label_remap", 119: "label_remap",
    24: "resample", 26: "resample", 44: "resample", 53: "resample", 86: "resample", 96: "resample",
    99: "resample", 158: "resample", 84: "resample+label_remap", 92: "resample+label_remap",
}
RESAMPLE_VOLUME_TOLERANCE = 0.10

# The window is applied only to volumes that pass the HU audit.
PREPROCESS_VERSION = 1
HU_AUDIT = {
    "air_percentile_max": -900.0,      # 0.5th percentile of the volume should reach air
    "hu_min_floor": -3100.0, "hu_max_ceiling": 4100.0,
    "tumor_median_range": (-50.0, 250.0),
}

# MedSAM2 oracle-localization prompting (see run_medsam2.py).
PROMPT = {
    "lesion_unit": "connected_component_per_instance",  # 26-connected components of each instance mask
    "key_slice": "largest_gt_area_slice",               # axial slice where that lesion's GT area is largest
    "box": "tight in-plane extent of the lesion on the key slice, [x_min, y_min, x_max, y_max], inclusive pixel indices",
    "propagation": "box on the key slice, forward then reverse (as upstream medsam2_infer_3D_CT.py); z range per z_extent",
    "z_extent": "unbounded",  # default z mode, see Z_MODES
    "postprocess": "largest_cc",                        # per-lesion largest 3D component (as upstream); no GT used
    "aggregation": "union of per-lesion predictions",
    "box_units": "native in-plane pixels (x = columns, y = rows)",
}
# z_extent modes: "unbounded" propagates through the whole volume; "gt_extent" bounds the propagation by the lesion's
# ground-truth z range. Both are reported separately.
Z_MODES = ("unbounded", "gt_extent")
SIZE_BINS_ML = (10.0, 50.0)   # predeclared tumor-size bins: <10, 10-50, >=50 mL
BOOTSTRAP = {"n": 2000, "seed": SEED}

# Official tue-mps/eomt (MIT), pinned. Needs its own conda env (torch 2.7.0, lightning 2.5.1, transformers 4.56.1, python 3.13.2).
EOMT = {
    "repo": "https://github.com/tue-mps/eomt",
    "commit": "aa017c34afbe023de9462b17ae6067b52fef9867",
    "license": "MIT",
    # EoMT-L pretrained on ADE20K semantic segmentation at 512x512.
    "ade20k_semantic_L512": {
        "hf_repo": "tue-mps/ade20k_semantic_eomt_large_512",
        "hf_revision": "aeb262f5a0bc609236d27f1277c3173ce57aeb27",
        "filename": "pytorch_model.bin",
        "size_bytes": 1264209218,
        "sha256": "314968b0cde91d3c85111041aeea4534abaa8ccc50a498f26db89e6469fcbb61",
    },
    # DINOv2-only initialisation (timm downloads the backbone).
    "dinov2_backbone": {"timm_name": "vit_large_patch14_reg4_dinov2", "hf_repo": "timm/vit_large_patch14_reg4_dinov2.lvd142m",
                        "hf_revision": "f3c408e77602bb412aa65fb03dfa0d5f95cb3832"},
}

# EoMT slice training (eomt_data.py, train_eomt.py).
EOMT_TRAIN = {
    "num_classes": 2,              # 0 = background, 1 = tumor
    "img_size": (512, 512),        # native slice size
    "neg_per_pos": 1.0,            # tumor-free slices sampled per tumor slice, redrawn every epoch (seeded)
    "scale_range": (0.75, 1.33),   # scale jitter; no flip, no colour jitter (gray CT)
    "batch_size": 8,
}

# Hybrid (run_hybrid.py).
HYBRID = {
    "box_rule": "same as the oracle prompt: tight in-plane box on the key slice (largest area) of each 26-connected component of the EoMT mask, no perturbation",
    "min_proposal_ml_grid": (0.0, 1.0, 2.0, 5.0, 10.0),   # components smaller than this are dropped; chosen on validation
    "selection": "highest mean per-patient validation 3D Dice of the hybrid; ties go to the smaller threshold",
    "z_mode": "unbounded",
}

"""
Utility module for path configuration, validation, and input discovery.

This module centralizes:
    - project path definitions
    - environment validation checks
    - image discovery helpers
"""

import os
from typing import List, Optional

# -----------------------------------------------------------------------------
# PATHS
# -----------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

HYPERSTYLE_DIR = os.path.join(PROJECT_ROOT, "external", "hyperstyle")

INPUT_DIR = os.path.join(PROJECT_ROOT, "data", "input")
INPUT_DIR_NESTED = os.path.join(INPUT_DIR, "input")

OUTPUT_BASE = os.path.join(PROJECT_ROOT, "data", "output")

MODEL_PATH = os.path.join(HYPERSTYLE_DIR, "pretrained_models", "hyperstyle_ffhq.pt")
ENCODER_PATH = os.path.join(HYPERSTYLE_DIR, "pretrained_models", "faces_w_encoder.pt")
STYLEGAN_PATH = os.path.join(HYPERSTYLE_DIR, "pretrained_models", "stylegan2-ffhq-config-f.pt")

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png")


# -----------------------------------------------------------------------------
# VALIDATION
# -----------------------------------------------------------------------------
def validate_environment() -> None:
    """
    Verify required HyperStyle resources exist.
    """
    if not os.path.isdir(HYPERSTYLE_DIR):
        raise FileNotFoundError(f"Missing HyperStyle repo: {HYPERSTYLE_DIR}")

    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"Missing model checkpoint: {MODEL_PATH}")

    if not os.path.isfile(ENCODER_PATH):
        raise FileNotFoundError(f"Missing encoder checkpoint: {ENCODER_PATH}")


def validate_hair_environment() -> None:
    """
    Verify StyleCLIP dependency (StyleGAN weights).
    """
    if not os.path.isfile(STYLEGAN_PATH):
        raise FileNotFoundError(f"Missing StyleGAN weights: {STYLEGAN_PATH}")


# -----------------------------------------------------------------------------
# INPUT HANDLING
# -----------------------------------------------------------------------------
def list_images(folder: str) -> List[str]:
    """
    Return sorted list of image filenames in a directory.
    """
    if not os.path.isdir(folder):
        return []

    return sorted(
        f for f in os.listdir(folder)
        if f.lower().endswith(VALID_EXTENSIONS)
    )


def get_input_dirs() -> List[str]:
    """
    Return existing input directories.
    """
    return [d for d in [INPUT_DIR, INPUT_DIR_NESTED] if os.path.isdir(d)]


def first_dir_with_images(dirs: List[str]) -> Optional[str]:
    """
    Return first directory that contains valid images.
    """
    for d in dirs:
        if list_images(d):
            return d
    return None
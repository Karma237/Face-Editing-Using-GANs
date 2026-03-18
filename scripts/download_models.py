"""
Download pretrained models for the Face-Editing pipeline.

Matches manual setup:
  cd external/hyperstyle
  mkdir -p pretrained_models
  gdown --id 1C3dEIIH1y8w1-zQMCyx7rDF0ndswSXh4 -O pretrained_models/hyperstyle_ffhq.pt
  gdown --id 1M-hsL3W_cJKs77xM1mwq2e9-J0_m7rHP -O pretrained_models/faces_w_encoder.pt
  gdown --id 1EM87UquaoQmk17Q8d5kYIAHqu0dkYqdT -O pretrained_models/stylegan2-ffhq-config-f.pt

Usage:
  python scripts/download_models.py
  python scripts/download_models.py --verify     # also load checkpoints to verify
  python scripts/download_models.py --minimal    # only hyperstyle + w_encoder (no StyleGAN)
"""

import argparse
import os
import subprocess
import sys

# -----------------------------------------------------------------------------
# PATHS
# -----------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
HYPERSTYLE_DIR = os.path.join(_PROJECT_ROOT, "external", "hyperstyle")
PRETRAINED_DIR = os.path.join(HYPERSTYLE_DIR, "pretrained_models")

# Google Drive file IDs (from notebook_utils.py HYPERSTYLE_PATHS, W_ENCODERS_PATHS)
GDRIVE_IDS = {
    "hyperstyle_ffhq.pt": "1C3dEIIH1y8w1-zQMCyx7rDF0ndswSXh4",
    "faces_w_encoder.pt": "1M-hsL3W_cJKs77xM1mwq2e9-J0_m7rHP",
    "stylegan2-ffhq-config-f.pt": "1EM87UquaoQmk17Q8d5kYIAHqu0dkYqdT",
}


def download_gdown(skip_stylegan: bool = False) -> None:
    """Download via gdown (same as manual: cd external/hyperstyle, gdown -O pretrained_models/...)."""
    os.makedirs(PRETRAINED_DIR, exist_ok=True)
    for fname, gid in GDRIVE_IDS.items():
        if skip_stylegan and fname == "stylegan2-ffhq-config-f.pt":
            continue
        out = os.path.join(PRETRAINED_DIR, fname)
        if os.path.isfile(out):
            print(f"Already exists: {out}")
            continue
        print(f"Downloading {fname}...")
        subprocess.run(
            ["gdown", "--id", gid, "-O", out],
            check=True,
            cwd=HYPERSTYLE_DIR,
        )


def verify_load() -> bool:
    """Load each checkpoint with torch to verify they are valid."""
    try:
        import torch
    except ImportError:
        print("Skipping verify: torch not installed")
        return True

    all_ok = True
    for fname in GDRIVE_IDS:
        p = os.path.join(PRETRAINED_DIR, fname)
        if not os.path.isfile(p):
            continue
        try:
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            print(f"  OK (loaded): {fname}")
        except Exception as e:
            print(f"  FAIL: {fname} - {e}")
            all_ok = False
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pretrained models")
    parser.add_argument(
        "--minimal",
        action="store_true",
        help="Only hyperstyle + w_encoder (no StyleGAN; hair edits need StyleGAN)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Load checkpoints with torch to verify they load correctly",
    )
    args = parser.parse_args()

    download_gdown(skip_stylegan=args.minimal)

    print("\nModels in:", PRETRAINED_DIR)
    for f in GDRIVE_IDS:
        if args.minimal and f == "stylegan2-ffhq-config-f.pt":
            continue
        p = os.path.join(PRETRAINED_DIR, f)
        print(f"  {'OK' if os.path.isfile(p) else 'MISSING'}: {f}")

    if args.verify:
        print("\nVerifying (torch.load)...")
        if not verify_load():
            sys.exit(1)


if __name__ == "__main__":
    main()

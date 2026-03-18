"""
Face editing pipeline for semantic manipulation of real face images.

Modes:
    1. Basic sweep: individual factor sweeps for age, smile, pose
    2. Multi-edit: combined age+smile+pose sweep (default 2 samples)
    3. Controlled: single-factor edits for any edit including hair
    4. Hair: all prompts or specific (--hair-target); each can be controlled

Backend:
    - HyperStyle + InterFaceGAN: age, smile, pose
    - HyperStyle + StyleCLIP: hair via text prompts

Usage examples:

    # Basic sweep (all images)
    python scripts/run_pipeline.py --input data/input --edits age smile pose hair

    # Limit to 2 images
    python scripts/run_pipeline.py --input data/input --edits age --n-images 2

    # Multi-edit (age+smile+pose, default 2 samples)
    python scripts/run_pipeline.py --input data/input --edits age smile pose

    # Controlled run
    python scripts/run_pipeline.py --input data/input --edits age pose \\
        --controlled --age-target older --pose-target left

    # Controlled hair (specific target)
    python scripts/run_pipeline.py --input data/input --edits hair --controlled --hair-target blonde

    # Run all controlled targets (age older+younger, smile+less_smile, pose left+right)
    python scripts/run_pipeline.py --input data/input --edits age smile --controlled --run-all-controlled-targets

    # Smile more for face_1 only, then less for face_1..5 (run twice)
    python scripts/run_pipeline.py --input data/input --edits smile --controlled --smile-target smile --n-images 1
    python scripts/run_pipeline.py --input data/input --edits smile --controlled --smile-target less_smile --n-images 5

Output structure:
    data/output/
    ├── edits/           # sweep mode
    │   ├── age/
    │   ├── smile/
    │   ├── pose/
    │   └── multi_edit/
    ├── controlled/       # single-factor mode (when --controlled)
    │   ├── age_older/
    │   ├── expression_smile/
    │   ├── pose_left/
    │   ├── hair_blonde/
    │   ├── hair_red/
    │   └── hair_wavy/
    └── hair_base/
"""

import argparse
import os
import sys
import shutil
import subprocess
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

# -----------------------------------------------------------------------------
# IMPORT SETUP
# -----------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from scripts.helpers import (
    ENCODER_PATH,
    HYPERSTYLE_DIR,
    INPUT_DIR,
    INPUT_DIR_NESTED,
    MODEL_PATH,
    OUTPUT_BASE,
    STYLEGAN_PATH,
    first_dir_with_images,
    get_input_dirs,
    validate_environment,
    validate_hair_environment,
)

# -----------------------------------------------------------------------------
# DEFAULTS (internal constants)
# -----------------------------------------------------------------------------
# Factor strength: magnitude of edit. Direction (older/younger, etc.) sets sign.
DEFAULT_AGE_STRENGTH = 3
DEFAULT_SMILE_STRENGTH = 3
DEFAULT_POSE_STRENGTH = 3

# Hair: (neutral_prompt, target_prompt) for StyleCLIP text-guided edits
# Style: long, curly, wavy | Color: blonde, red
HAIR_PROMPTS = {
    "long": ("face with hair", "face with long hair"),
    "curly": ("face with hair", "face with curly hair"),
    "wavy": ("face with hair", "face with wavy hair"),
    "blonde": ("face with hair", "face with blonde hair"),
    "red": ("face with hair", "face with red hair"),
}


# -----------------------------------------------------------------------------
# ARGUMENT PARSER
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run semantic face edits with HyperStyle and StyleCLIP."
    )

    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Input image directory. If omitted, uses default project input folders.",
    )

    parser.add_argument(
        "--edits",
        nargs="+",
        choices=["age", "smile", "pose", "hair"],
        default=["age", "smile", "pose", "hair"],
        help="Edits to run.",
    )

    parser.add_argument(
        "--controlled",
        action="store_true",
        help="Enable single-factor controlled mode in addition to sweep mode.",
    )
    parser.add_argument(
        "--run-all-controlled-targets",
        action="store_true",
        help="Run all targets for each edit (age: older+younger, smile: smile+less_smile, pose: left+right).",
    )

    parser.add_argument(
        "--age-target",
        choices=["older", "younger"],
        default="older",
        help="Target direction for age edit (controlled mode).",
    )
    parser.add_argument(
        "--smile-target",
        choices=["smile", "less_smile"],
        default="smile",
        help="Target direction for expression edit (controlled mode).",
    )
    parser.add_argument(
        "--pose-target",
        choices=["right", "left"],
        default="right",
        help="Target direction for pose edit (controlled mode).",
    )
    parser.add_argument(
        "--hair-target",
        choices=list(HAIR_PROMPTS.keys()),
        default=None,
        help="Single hair edit to run. If omitted, runs all hair edits.",
    )

    parser.add_argument(
        "--age-strength",
        type=int,
        default=DEFAULT_AGE_STRENGTH,
        help="Age edit strength (sweep range and controlled factor).",
    )
    parser.add_argument(
        "--smile-strength",
        type=int,
        default=DEFAULT_SMILE_STRENGTH,
        help="Smile edit strength.",
    )
    parser.add_argument(
        "--pose-strength",
        type=int,
        default=DEFAULT_POSE_STRENGTH,
        help="Pose edit strength.",
    )

    parser.add_argument(
        "--n-images",
        type=int,
        default=None,
        help="Number of images to process. If omitted, process all. Multi-edit uses --multi-edit-samples.",
    )
    parser.add_argument(
        "--multi-edit-samples",
        type=int,
        default=2,
        help="Number of images for multi-edit (age+smile+pose). Default 2.",
    )

    args = parser.parse_args()
    for name, value in {
        "age-strength": args.age_strength,
        "smile-strength": args.smile_strength,
        "pose-strength": args.pose_strength,
    }.items():
        if value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
    if args.n_images is not None and args.n_images <= 0:
        raise ValueError("--n-images must be a positive integer.")
    if args.multi_edit_samples <= 0:
        raise ValueError("--multi-edit-samples must be a positive integer.")
    return args


def get_runtime_input_dirs(args: argparse.Namespace) -> List[str]:
    """Return input directories: --input if set, else default project dirs."""
    if args.input is not None:
        if not os.path.isdir(args.input):
            raise FileNotFoundError(f"Input directory not found: {args.input}")
        return [args.input]
    dirs = get_input_dirs()
    if not dirs:
        raise FileNotFoundError(
            f"No default input directories found: {INPUT_DIR}, {INPUT_DIR_NESTED}"
        )
    return dirs


def get_controlled_factor(edit_type: str, target: str, strength: int) -> int:
    """
    Map direction (target) to signed factor for InterFaceGAN.
    Positive direction (older, smile, right) -> +strength.
    Negative direction (younger, less_smile, left) -> -strength.
    """
    positive_targets = {
        "age": {"older"},
        "smile": {"smile"},
        "pose": {"right"},
    }
    return strength if target in positive_targets[edit_type] else -strength


# -----------------------------------------------------------------------------
# EDIT HELPERS
# -----------------------------------------------------------------------------
def _extract_edit_column(src_path: str, out_path: str) -> None:
    """
    Extract the edit column (3rd of 3) from controlled output.
    HyperStyle produces: [input | inversion | edit] side-by-side.
    We keep only the edit for cleaner controlled/ output.
    """
    img = Image.open(src_path).convert("RGB")
    arr = np.array(img)
    w = arr.shape[1]
    cell = w // 3
    crop = arr[:, 2 * cell : 3 * cell]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    Image.fromarray(crop).save(out_path)


def _run_controlled(
    edit_type: str,
    target: str,
    strength: int,
    input_dirs: List[str],
    n_images: Optional[int] = None,
) -> None:
    """
    Run single-factor (controlled) edit for age/smile/pose.
    Uses direction (target) + strength to compute signed factor.
    Output: controlled/{edit_type}_{target}/ with extracted edit images.
    """
    data_path = first_dir_with_images(input_dirs)
    if not data_path:
        return
    factor = get_controlled_factor(edit_type, target, strength)
    out_name = {
        ("smile", "smile"): "expression_smile",
        ("smile", "less_smile"): "expression_less_smile",
    }.get((edit_type, target), f"{edit_type}_{target}")
    work_dir = os.path.join(OUTPUT_BASE, "controlled", out_name)
    if os.path.isdir(work_dir):
        shutil.rmtree(work_dir)
    run_hyperstyle_edit(
        data_path,
        [edit_type],
        work_dir,
        keep_coupled=False,
        factor=factor,
        n_images=n_images,
    )
    results_dir = os.path.join(work_dir, "editing_results", edit_type)
    if not os.path.isdir(results_dir):
        raise FileNotFoundError(f"Expected controlled results not found: {results_dir}")
    for fname in os.listdir(results_dir):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        _extract_edit_column(
            os.path.join(results_dir, fname),
            os.path.join(work_dir, fname),
        )
    shutil.rmtree(os.path.join(work_dir, "editing_results"), ignore_errors=True)
    print(f"  Controlled: {work_dir}")


def _copy_hair_to_controlled(hair_target: str) -> None:
    """
    Copy StyleCLIP hair output to controlled/hair_<target>/.
    Keeps controlled/ layout consistent for all edit types.
    """
    neutral, target_text = HAIR_PROMPTS[hair_target]
    src_dir = os.path.join(
        OUTPUT_BASE, "hair_base", "styleclip_edits",
        f"{neutral}_to_{target_text}"
    )
    if not os.path.isdir(src_dir):
        return
    dst_dir = os.path.join(OUTPUT_BASE, "controlled", f"hair_{hair_target}")
    if os.path.isdir(dst_dir):
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)
    print(f"  Controlled: {dst_dir}")


# -----------------------------------------------------------------------------
# BACKEND
# -----------------------------------------------------------------------------
def run_hyperstyle_edit(
    data_path: str,
    edit_types: List[str],
    exp_dir: str,
    keep_coupled: bool,
    n_images: Optional[int] = None,
    factor_range: Optional[int] = None,
    factor: Optional[int] = None,
) -> None:
    """
    Execute InterFaceGAN edits via HyperStyle subprocess.

    Sweep mode: factor_range (e.g. 3) -> range -3..3, multiple outputs per image.
    Controlled mode: factor (e.g. +3 or -3) -> single output per image.
    keep_coupled: if False, remove editing_coupled dir (single-edit outputs only).
    """
    os.makedirs(exp_dir, exist_ok=True)
    rel = lambda p: os.path.relpath(p, HYPERSTYLE_DIR)

    cmd = [
        "python", "editing/inference_face_editing.py",
        "--exp_dir", rel(exp_dir),
        "--checkpoint_path", rel(MODEL_PATH),
        "--data_path", rel(data_path),
        "--load_w_encoder",
        "--w_encoder_checkpoint_path", rel(ENCODER_PATH),
        "--edit_directions", ",".join(edit_types),
        "--test_batch_size", "1" if factor is not None else "2",
    ]
    if factor is not None:
        cmd.append("--resize_outputs")
        cmd.extend(["--factor", str(factor)])
    else:
        if factor_range is None:
            raise ValueError("factor_range must be provided in sweep mode.")
        cmd.extend(["--factor_range", str(factor_range)])

    if n_images is not None:
        cmd.extend(["--n_images", str(n_images)])

    subprocess.run(cmd, check=True, cwd=HYPERSTYLE_DIR)

    if not keep_coupled:
        coupled = os.path.join(exp_dir, "editing_coupled")
        if os.path.isdir(coupled):
            shutil.rmtree(coupled)


def run_styleclip_hair_pipeline(
    data_path: str,
    hair_edits: List[Tuple[str, str]],
    n_images: Optional[int] = None,
) -> None:
    """
    Perform hair edits via StyleCLIP (text prompts).
    Step 1: HyperStyle inference -> latents + weight_deltas.
    Step 2: StyleCLIP edit for each (neutral, target) prompt pair.
    """
    hair_base = os.path.join(OUTPUT_BASE, "hair_base")
    os.makedirs(hair_base, exist_ok=True)

    rel = lambda p: os.path.relpath(p, HYPERSTYLE_DIR)

    inference_cmd = [
        "python", "scripts/inference.py",
        "--exp_dir", rel(hair_base),
        "--checkpoint_path", rel(MODEL_PATH),
        "--data_path", rel(data_path),
        "--load_w_encoder",
        "--w_encoder_checkpoint_path", rel(ENCODER_PATH),
        "--save_weight_deltas",
    ]
    if n_images is not None:
        inference_cmd.extend(["--n_images", str(n_images)])
    subprocess.run(inference_cmd, check=True, cwd=HYPERSTYLE_DIR)

    weight_deltas = os.path.join(hair_base, "weight_deltas")
    for neutral, target in hair_edits:
        edit_cmd = [
            "python", "editing/styleclip/edit.py",
            "--exp_dir", rel(hair_base),
            "--weight_deltas_path", rel(weight_deltas),
            "--neutral_text", neutral,
            "--target_text", target,
            "--stylegan_weights", rel(STYLEGAN_PATH),
        ]
        if n_images is not None:
            edit_cmd.extend(["--n_images", str(n_images)])
        subprocess.run(edit_cmd, check=True, cwd=HYPERSTYLE_DIR)


# -----------------------------------------------------------------------------
# TASK FUNCTIONS
# -----------------------------------------------------------------------------
def change_age_of_person(input_dirs: List[str], args: argparse.Namespace) -> None:
    data_path = first_dir_with_images(input_dirs)
    if not data_path:
        return
    print("\n[Age]")
    run_hyperstyle_edit(
        data_path,
        ["age"],
        os.path.join(OUTPUT_BASE, "edits", "age"),
        keep_coupled=False,
        factor_range=args.age_strength,
        n_images=args.n_images,
    )
    if args.controlled:
        targets = (
            ["older", "younger"]
            if args.run_all_controlled_targets
            else [args.age_target]
        )
        for t in targets:
            _run_controlled("age", t, args.age_strength, input_dirs, args.n_images)


def change_facial_expressions(input_dirs: List[str], args: argparse.Namespace) -> None:
    data_path = first_dir_with_images(input_dirs)
    if not data_path:
        return
    print("\n[Expression]")
    run_hyperstyle_edit(
        data_path,
        ["smile"],
        os.path.join(OUTPUT_BASE, "edits", "smile"),
        keep_coupled=False,
        factor_range=args.smile_strength,
        n_images=args.n_images,
    )
    if args.controlled:
        targets = (
            ["smile", "less_smile"]
            if args.run_all_controlled_targets
            else [args.smile_target]
        )
        for t in targets:
            _run_controlled("smile", t, args.smile_strength, input_dirs, args.n_images)


def change_pose_of_head(input_dirs: List[str], args: argparse.Namespace) -> None:
    data_path = first_dir_with_images(input_dirs)
    if not data_path:
        return
    print("\n[Pose]")
    run_hyperstyle_edit(
        data_path,
        ["pose"],
        os.path.join(OUTPUT_BASE, "edits", "pose"),
        keep_coupled=False,
        factor_range=args.pose_strength,
        n_images=args.n_images,
    )
    if args.controlled:
        targets = (
            ["left", "right"]
            if args.run_all_controlled_targets
            else [args.pose_target]
        )
        for t in targets:
            _run_controlled("pose", t, args.pose_strength, input_dirs, args.n_images)


def change_hair_style_and_color(input_dirs: List[str], args: argparse.Namespace) -> None:
    data_path = first_dir_with_images(input_dirs)
    if not data_path:
        return
    print("\n[Hair]")
    validate_hair_environment()
    edits = (
        [HAIR_PROMPTS[args.hair_target]]
        if args.hair_target
        else list(HAIR_PROMPTS.values())
    )
    n_images = args.n_images
    run_styleclip_hair_pipeline(data_path, edits, n_images=n_images)
    if args.controlled:
        for target in ([args.hair_target] if args.hair_target else list(HAIR_PROMPTS.keys())):
            _copy_hair_to_controlled(target)


def _run_multi_edit(input_dirs: List[str], args: argparse.Namespace) -> None:
    """
    Run combined age+smile+pose sweep (all 3 in one pass).
    Only runs when age, smile, pose are all in --edits.
    Uses --multi-edit-samples (default 2) for image count.
    """
    if not all(edit in args.edits for edit in ["age", "smile", "pose"]):
        return
    data_path = first_dir_with_images(input_dirs)
    if not data_path:
        return

    print("\n[Multi-edit]")
    strength = max(args.age_strength, args.smile_strength, args.pose_strength)
    run_hyperstyle_edit(
        data_path,
        ["age", "smile", "pose"],
        os.path.join(OUTPUT_BASE, "edits", "multi_edit"),
        keep_coupled=True,
        n_images=args.multi_edit_samples,
        factor_range=strength,
    )


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------
def main() -> None:
    """Parse args, validate env, run selected edits (sweep + controlled + multi-edit)."""
    args = parse_args()
    validate_environment()
    os.makedirs(OUTPUT_BASE, exist_ok=True)

    input_dirs = get_runtime_input_dirs(args)

    for edit in ["age", "smile", "pose"]:
        p = os.path.join(OUTPUT_BASE, "edits", edit, "editing_coupled")
        if os.path.isdir(p):
            shutil.rmtree(p)

    if "age" in args.edits:
        change_age_of_person(input_dirs, args)
    if "smile" in args.edits:
        change_facial_expressions(input_dirs, args)
    if "pose" in args.edits:
        change_pose_of_head(input_dirs, args)
    if "hair" in args.edits:
        change_hair_style_and_color(input_dirs, args)

    _run_multi_edit(input_dirs, args)

    print("\nDone. Outputs saved in:", OUTPUT_BASE)


if __name__ == "__main__":
    main()

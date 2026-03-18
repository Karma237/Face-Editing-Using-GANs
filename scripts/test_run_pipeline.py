"""
Test suite for run_pipeline.py.

================================================================================
WHAT THIS MODULE TESTS
================================================================================

UNIT TESTS (run by default, no GPU required)
--------------------------------------------

  TestParseArgs
    - test_default_edits          Default --edits is [age, smile, pose, hair]
    - test_single_edit            --edits age parses correctly
    - test_controlled_flag         --controlled sets flag
    - test_custom_strengths        --age-strength, --smile-strength, --pose-strength
    - test_hair_target             --hair-target blonde
    - test_negative_age_strength   Rejects --age-strength -1
    - test_zero_smile_strength     Rejects --smile-strength 0
    - test_n_images                --n-images 2
    - test_multi_edit_samples       Default --multi-edit-samples is 2

  TestGetControlledFactor
    - test_age_older_positive      older -> +strength
    - test_age_younger_negative    younger -> -strength
    - test_smile_positive          smile -> +strength
    - test_smile_less_smile        less_smile -> -strength
    - test_pose_right_positive     right -> +strength
    - test_pose_left_negative      left -> -strength

  TestGetRuntimeInputDirs
    - test_custom_input_used       --input /path uses that dir
    - test_missing_input_raises    Missing --input path raises FileNotFoundError

INTEGRATION TESTS (run with --integration, requires GPU + data/input images)
---------------------------------------------------------------------------

  TestPipelineScenarios
    - test_scenario_basic_sweep_age       Basic sweep: age only
    - test_scenario_basic_sweep_smile    Basic sweep: smile only
    - test_scenario_basic_sweep_pose     Basic sweep: pose only
    - test_scenario_sweep_custom_strengths  Sweep with --age-strength 2 etc.
    - test_scenario_controlled_age_pose  Controlled: age older + pose left
    - test_scenario_controlled_hair_blonde  Controlled hair: --hair-target blonde
    - test_scenario_n_images_limit       --n-images 1 limits to 1 image
    - test_scenario_multi_edit           Multi-edit (age+smile+pose) creates multi_edit/

================================================================================
USAGE
================================================================================

  python scripts/test_run_pipeline.py              # unit tests only (fast)
  python scripts/test_run_pipeline.py -v           # verbose
  python scripts/test_run_pipeline.py --integration  # include pipeline runs (slow, GPU)
"""

import argparse
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

# -----------------------------------------------------------------------------
# IMPORT SETUP
# -----------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


# -----------------------------------------------------------------------------
# UNIT TESTS (no subprocess, no GPU)
# -----------------------------------------------------------------------------
class TestParseArgs(unittest.TestCase):
    """CLI argument parsing and validation (strengths must be positive)."""

    def test_default_edits(self):
        with patch.object(sys, "argv", ["run_pipeline.py"]):
            from scripts.run_pipeline import parse_args
            args = parse_args()
            self.assertEqual(args.edits, ["age", "smile", "pose", "hair"])

    def test_single_edit(self):
        with patch.object(sys, "argv", [
            "run_pipeline.py", "--input", "/tmp", "--edits", "age"
        ]):
            from scripts.run_pipeline import parse_args
            args = parse_args()
            self.assertEqual(args.edits, ["age"])

    def test_controlled_flag(self):
        with patch.object(sys, "argv", [
            "run_pipeline.py", "--input", "/tmp", "--edits", "age", "--controlled"
        ]):
            from scripts.run_pipeline import parse_args
            args = parse_args()
            self.assertTrue(args.controlled)

    def test_custom_strengths(self):
        with patch.object(sys, "argv", [
            "run_pipeline.py", "--input", "/tmp", "--edits", "age",
            "--age-strength", "4", "--smile-strength", "2", "--pose-strength", "3"
        ]):
            from scripts.run_pipeline import parse_args
            args = parse_args()
            self.assertEqual(args.age_strength, 4)
            self.assertEqual(args.smile_strength, 2)
            self.assertEqual(args.pose_strength, 3)

    def test_hair_target(self):
        with patch.object(sys, "argv", [
            "run_pipeline.py", "--input", "/tmp", "--edits", "hair", "--hair-target", "blonde"
        ]):
            from scripts.run_pipeline import parse_args
            args = parse_args()
            self.assertEqual(args.hair_target, "blonde")

    def test_negative_age_strength_raises(self):
        with patch.object(sys, "argv", [
            "run_pipeline.py", "--input", "/tmp", "--edits", "age", "--age-strength", "-1"
        ]):
            from scripts.run_pipeline import parse_args
            with self.assertRaises(ValueError) as ctx:
                parse_args()
            self.assertIn("age-strength", str(ctx.exception))

    def test_zero_smile_strength_raises(self):
        with patch.object(sys, "argv", [
            "run_pipeline.py", "--input", "/tmp", "--edits", "age", "--smile-strength", "0"
        ]):
            from scripts.run_pipeline import parse_args
            with self.assertRaises(ValueError) as ctx:
                parse_args()
            self.assertIn("smile-strength", str(ctx.exception))

    def test_n_images(self):
        with patch.object(sys, "argv", [
            "run_pipeline.py", "--input", "/tmp", "--edits", "age", "--n-images", "2"
        ]):
            from scripts.run_pipeline import parse_args
            args = parse_args()
            self.assertEqual(args.n_images, 2)

    def test_multi_edit_samples_default(self):
        with patch.object(sys, "argv", [
            "run_pipeline.py", "--input", "/tmp", "--edits", "age"
        ]):
            from scripts.run_pipeline import parse_args
            args = parse_args()
            self.assertEqual(args.multi_edit_samples, 2)


class TestGetControlledFactor(unittest.TestCase):
    """Direction -> signed factor: older/+N, younger/-N, smile/+N, less_smile/-N, etc."""

    def setUp(self):
        from scripts.run_pipeline import get_controlled_factor
        self.fn = get_controlled_factor

    def test_age_older_positive(self):
        self.assertEqual(self.fn("age", "older", 3), 3)

    def test_age_younger_negative(self):
        self.assertEqual(self.fn("age", "younger", 3), -3)

    def test_smile_positive(self):
        self.assertEqual(self.fn("smile", "smile", 2), 2)

    def test_smile_less_smile_negative(self):
        self.assertEqual(self.fn("smile", "less_smile", 2), -2)

    def test_pose_right_positive(self):
        self.assertEqual(self.fn("pose", "right", 4), 4)

    def test_pose_left_negative(self):
        self.assertEqual(self.fn("pose", "left", 4), -4)


class TestGetRuntimeInputDirs(unittest.TestCase):
    """Input dir resolution: --input overrides defaults; missing path raises."""

    def test_custom_input_used(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(sys, "argv", ["run_pipeline.py", "--input", d]):
                from scripts.run_pipeline import parse_args, get_runtime_input_dirs
                args = parse_args()
                dirs = get_runtime_input_dirs(args)
                self.assertEqual(dirs, [d])

    def test_missing_input_raises(self):
        with patch.object(sys, "argv", [
            "run_pipeline.py", "--input", "/nonexistent/path/xyz"
        ]):
            from scripts.run_pipeline import parse_args, get_runtime_input_dirs
            args = parse_args()
            with self.assertRaises(FileNotFoundError) as ctx:
                get_runtime_input_dirs(args)
            self.assertIn("Input directory not found", str(ctx.exception))


# -----------------------------------------------------------------------------
# INTEGRATION TESTS (subprocess run_pipeline.py, requires GPU + data/input)
# -----------------------------------------------------------------------------
def run_pipeline_cmd(cmd_args: list) -> tuple[int, str]:
    """Run run_pipeline.py with given args. Returns (exit_code, output)."""
    import subprocess
    full_cmd = [sys.executable, os.path.join(_SCRIPT_DIR, "run_pipeline.py")] + cmd_args
    result = subprocess.run(
        full_cmd,
        capture_output=True,
        text=True,
        cwd=_PROJECT_ROOT,
        timeout=300,
    )
    return result.returncode, result.stdout + result.stderr


class TestPipelineScenarios(unittest.TestCase):
    """
    End-to-end pipeline runs. Each test invokes run_pipeline.py with specific args
    and asserts exit code 0 and expected output dirs. Skips if data/input has no images.
    """

    @classmethod
    def setUpClass(cls):
        cls.input_dir = os.path.join(_PROJECT_ROOT, "data", "input")
        cls.has_input = os.path.isdir(cls.input_dir) and any(
            f.lower().endswith((".jpg", ".jpeg", ".png"))
            for f in os.listdir(cls.input_dir)
        )

    def _skip_if_no_input(self):
        if not self.has_input:
            self.skipTest("data/input has no images; skipping integration test")

    def test_scenario_basic_sweep_age(self):
        """Scenario: Basic sweep run - age only."""
        self._skip_if_no_input()
        code, out = run_pipeline_cmd([
            "--input", self.input_dir,
            "--edits", "age",
        ])
        self.assertEqual(code, 0, f"Failed: {out}")
        out_dir = os.path.join(_PROJECT_ROOT, "data", "output", "edits", "age")
        self.assertTrue(os.path.isdir(out_dir), f"Expected {out_dir}")

    def test_scenario_basic_sweep_smile(self):
        """Scenario: Basic sweep - smile only."""
        self._skip_if_no_input()
        code, out = run_pipeline_cmd([
            "--input", self.input_dir,
            "--edits", "smile",
        ])
        self.assertEqual(code, 0, f"Failed: {out}")

    def test_scenario_basic_sweep_pose(self):
        """Scenario: Basic sweep - pose only."""
        self._skip_if_no_input()
        code, out = run_pipeline_cmd([
            "--input", self.input_dir,
            "--edits", "pose",
        ])
        self.assertEqual(code, 0, f"Failed: {out}")

    def test_scenario_sweep_custom_strengths(self):
        """Scenario: Sweep with custom strengths."""
        self._skip_if_no_input()
        code, out = run_pipeline_cmd([
            "--input", self.input_dir,
            "--edits", "age", "smile", "pose",
            "--age-strength", "2", "--smile-strength", "2", "--pose-strength", "2",
        ])
        self.assertEqual(code, 0, f"Failed: {out}")

    def test_scenario_controlled_age_pose(self):
        """Scenario: Controlled run - age + pose."""
        self._skip_if_no_input()
        code, out = run_pipeline_cmd([
            "--input", self.input_dir,
            "--edits", "age", "pose",
            "--controlled",
            "--age-target", "older", "--age-strength", "2",
            "--pose-target", "left", "--pose-strength", "2",
        ])
        self.assertEqual(code, 0, f"Failed: {out}")
        age_dir = os.path.join(_PROJECT_ROOT, "data", "output", "controlled", "age_older")
        pose_dir = os.path.join(_PROJECT_ROOT, "data", "output", "controlled", "pose_left")
        self.assertTrue(os.path.isdir(age_dir), f"Expected {age_dir}")
        self.assertTrue(os.path.isdir(pose_dir), f"Expected {pose_dir}")

    def test_scenario_controlled_hair_blonde(self):
        """Scenario: Controlled hair run - hair-target blonde."""
        self._skip_if_no_input()
        code, out = run_pipeline_cmd([
            "--input", self.input_dir,
            "--edits", "hair",
            "--controlled",
            "--hair-target", "blonde",
        ])
        self.assertEqual(code, 0, f"Failed: {out}")
        hair_dir = os.path.join(_PROJECT_ROOT, "data", "output", "hair_base")
        controlled_hair = os.path.join(_PROJECT_ROOT, "data", "output", "controlled", "hair_blonde")
        self.assertTrue(os.path.isdir(hair_dir), f"Expected {hair_dir}")
        self.assertTrue(os.path.isdir(controlled_hair), f"Expected {controlled_hair}")

    def test_scenario_n_images_limit(self):
        """Scenario: Limit to 1 image."""
        self._skip_if_no_input()
        code, out = run_pipeline_cmd([
            "--input", self.input_dir,
            "--edits", "age",
            "--n-images", "1",
        ])
        self.assertEqual(code, 0, f"Failed: {out}")

    def test_scenario_multi_edit(self):
        """Scenario: Multi-edit (age+smile+pose, default 2 samples)."""
        self._skip_if_no_input()
        code, out = run_pipeline_cmd([
            "--input", self.input_dir,
            "--edits", "age", "smile", "pose",
            "--age-strength", "2", "--smile-strength", "2", "--pose-strength", "2",
        ])
        self.assertEqual(code, 0, f"Failed: {out}")
        multi_dir = os.path.join(_PROJECT_ROOT, "data", "output", "edits", "multi_edit")
        self.assertTrue(os.path.isdir(multi_dir), f"Expected {multi_dir}")


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Test run_pipeline.py")
    parser.add_argument(
        "--integration",
        action="store_true",
        help="Run integration tests (pipeline subprocess). Requires GPU + input images.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Verbose output.",
    )
    args, unittest_args = parser.parse_known_args()

    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])

    if not args.integration:
        def _suite_class_name(s):
            if hasattr(s, "_tests") and s._tests:
                first = s._tests[0]
                return getattr(first, "__class__", type(first)).__name__
            return None

        suite._tests = [
            t for t in suite._tests
            if _suite_class_name(t) != "TestPipelineScenarios"
        ]

    runner = unittest.TextTestRunner(verbosity=2 if args.verbose else 1)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
"""CPU-only matrix/runner checks; also runnable with plain Python, without torch."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path

ONE_CARD = Path(__file__).resolve().parents[2] / "e2e/pull_request/one_card"
SPEC = importlib.util.spec_from_file_location("dsa_mxfp8_cases", ONE_CARD / "dsa_mxfp8_cases.py")
manifest = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = manifest
SPEC.loader.exec_module(manifest)


class TestMatrixCoverage(unittest.TestCase):
    def test_long_context_cartesian_product(self):
        actual = {
            (case.lengths[0], len(case.lengths), case.query_lengths[0], case.ratio, case.hif8)
            for case in manifest.cases()
            if case.name.startswith("decode-l")
        }
        expected = set(product((65536, 131072), (1, 2, 3, 4, 7, 8, 11, 16), (1, 2, 3), (1, 4, 128), (False, True)))
        self.assertEqual(actual, expected)
        self.assertEqual(len(actual), 288)

    def test_prefill_uniform_and_ragged(self):
        all_cases = manifest.cases()
        uniform = [case for case in all_cases if case.name.startswith("prefill-4096")]
        self.assertEqual(len(uniform), 48)
        self.assertEqual({len(case.lengths) for case in uniform}, set(manifest.BATCH_SIZES))
        ragged = [case for case in all_cases if case.name.startswith("prefill-ragged-c")]
        self.assertEqual(len(ragged), 6)
        for case in ragged:
            self.assertEqual(case.query_lengths, (2335, 4091, 4558, 1039, 1001, 78))
            self.assertEqual(case.lengths, case.query_lengths)
        appended = [case for case in all_cases if case.name.startswith("prefill-ragged-prefix")]
        self.assertEqual(len(appended), 6)
        for case in appended:
            self.assertEqual(max(case.lengths), 131072)
            self.assertTrue(any(length > q for length, q in zip(case.lengths, case.query_lengths)))

    def test_valid_and_paired(self):
        all_cases = manifest.cases()
        self.assertEqual(len(all_cases), 438)
        self.assertEqual(len({case.name for case in all_cases}), len(all_cases))
        for case in all_cases:
            self.assertEqual(len(case.lengths), len(case.query_lengths))
            self.assertTrue(all(0 < q <= length for length, q in zip(case.lengths, case.query_lengths)))
            if case.mode == "decode":
                self.assertEqual(len(set(case.query_lengths)), 1)
            counterpart = case.name[:-1] + str(1 - int(case.hif8))
            other = next(other for other in all_cases if other.name == counterpart)
            self.assertEqual(case.lengths, other.lengths)
            self.assertEqual(case.query_lengths, other.query_lengths)
            self.assertEqual(case.seed, other.seed)

    def test_manifest_json_round_trip(self):
        for case in manifest.cases():
            self.assertEqual(case.to_dict(), json.loads(json.dumps(case.to_dict())))

    def test_resume_completed_fixture_without_npu(self):
        runner_spec = importlib.util.spec_from_file_location("dsa_matrix_runner", ONE_CARD / "run_dsa_mxfp8_matrix.py")
        runner = importlib.util.module_from_spec(runner_spec)
        runner_spec.loader.exec_module(runner)
        case = manifest.cases()[0]
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            record = dict(cases=[case.to_dict()], source_hashes=runner.source_hashes())
            (folder / "manifest.json").write_text(json.dumps(record), encoding="utf-8")
            # Synthetic runner unit fixture, never part of the NPU result artifacts.
            (folder / f"{case.name}.json").write_text(json.dumps({"passed": True}), encoding="utf-8")
            (folder / f"{case.name}.status.json").write_text(
                json.dumps(dict(name=case.name, passed=True, returncode=0)), encoding="utf-8"
            )
            completed = subprocess.run(
                [
                    sys.executable,
                    str(ONE_CARD / "run_dsa_mxfp8_matrix.py"),
                    "--resume",
                    "--skip-regressions",
                    "--case",
                    case.name,
                    "--output",
                    directory,
                ],
                capture_output=True,
                text=True,
                check=True,
                env=os.environ | {"ASCEND_RT_VISIBLE_DEVICES": "99"},
            )
            self.assertIn("cached PASS", completed.stdout)
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["completed"] and summary["passed"])
            self.assertFalse(summary["full_matrix"])

    def test_cpu_only_cli_manifest(self):
        completed = subprocess.run(
            [sys.executable, str(ONE_CARD / "run_dsa_mxfp8_matrix.py"), "--list", "--case", "decode-l131072-b7-*"],
            capture_output=True,
            text=True,
            check=True,
        )
        output = json.loads(completed.stdout)
        self.assertEqual(output["count"], 18)
        self.assertTrue(all(case["lengths"] == [131072] * 7 for case in output["cases"]))


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: Apache-2.0
"""Run isolated NPU cases with durable logs/results; --list needs only Python."""

import argparse
import fnmatch
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from dsa_mxfp8_cases import cases


def source_hashes():
    root = Path(__file__).resolve().parents[4]
    paths = (
        "vllm_ascend/attention/kv_quant_sparse_attn_triton_optimize.py",
        "vllm_ascend/attention/kv_quant_sparse_attn_sharedkv_reference.py",
        "vllm_ascend/attention/pseudo_quant.py",
        *(
            "tests/e2e/pull_request/one_card/" + name
            for name in (
                "dsa_mxfp8_cases.py",
                "bench_dsa_hif8_optimize.py",
                "test_dsa_mxfp8_matrix.py",
                "test_dsa_hif8_optimize.py",
                "run_dsa_mxfp8_matrix.py",
            )
        ),
    )
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Print the selected manifest without importing torch")
    parser.add_argument(
        "--case", action="append", default=[], help="Shell-style case name filter; repeat to select a union"
    )
    parser.add_argument("--output", type=Path, default=Path("dsa-mxfp8-results"))
    parser.add_argument("--resume", action="store_true", help="Reuse PASS files only when all source hashes match")
    parser.add_argument(
        "--skip-regressions", action="store_true", help="Partial run: omit the quantization/masking/contract suite"
    )
    parser.add_argument("--timeout", type=int, default=7200, help="Seconds per isolated case")
    args = parser.parse_args()
    selected = [case for case in cases() if not args.case or any(fnmatch.fnmatchcase(case.name, p) for p in args.case)]
    if not selected:
        parser.error("No matching cases")
    manifest = [case.to_dict() for case in selected]
    if args.list:
        print(json.dumps(dict(count=len(manifest), cases=manifest), indent=2))
        return 0
    device = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if not device.isdigit():
        parser.error("Set ASCEND_RT_VISIBLE_DEVICES to one confirmed idle physical NPU")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes()
    old_path = folder / "manifest.json"
    expected = dict(cases=manifest, source_hashes=hashes)
    if old_path.exists():
        previous = json.loads(old_path.read_text(encoding="utf-8"))
        if previous != expected:
            parser.error("Output contains a different manifest/source revision; choose a new output directory")
        if not args.resume:
            parser.error("Output already exists; use --resume or choose a new directory")
    old_path.write_text(json.dumps(expected, indent=2), encoding="utf-8")
    here = Path(__file__).resolve().parent
    jobs = []
    if not args.skip_regressions:
        jobs.append(("regressions", [sys.executable, str(here / "test_dsa_hif8_optimize.py")]))
    for case in selected:
        jobs.append(
            (
                case.name,
                [
                    sys.executable,
                    str(here / "test_dsa_mxfp8_matrix.py"),
                    "--case",
                    case.name,
                    "--output",
                    str(folder / f"{case.name}.json"),
                ],
            )
        )
    statuses = []
    summary = dict(
        physical_npu=device,
        source_hashes=hashes,
        expected_jobs=len(jobs),
        full_matrix=not args.case and not args.skip_regressions,
        completed=False,
        passed=False,
        results=statuses,
    )

    def save_summary():
        (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_summary()
    for index, (name, command) in enumerate(jobs):
        status_file = folder / f"{name}.status.json"
        if args.resume and status_file.exists():
            status = json.loads(status_file.read_text(encoding="utf-8"))
            result_file = folder / f"{name}.json"
            result_exists = name == "regressions" or (
                result_file.exists() and json.loads(result_file.read_text(encoding="utf-8")).get("passed") is True
            )
            if status.get("passed") is True and result_exists:
                statuses.append(status)
                save_summary()
                print(f"[{index + 1}/{len(jobs)}] cached PASS {name}", flush=True)
                continue
        begin = time.monotonic()
        print(f"[{index + 1}/{len(jobs)}] START {name}", flush=True)
        try:
            with (folder / f"{name}.log").open("w", encoding="utf-8") as log:
                proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout, check=False)
            returncode = proc.returncode
        except subprocess.TimeoutExpired:
            returncode = -1
        result_file = folder / f"{name}.json"
        result_valid = name == "regressions" or (
            result_file.exists() and json.loads(result_file.read_text(encoding="utf-8")).get("passed") is True
        )
        status = dict(
            name=name, passed=returncode == 0 and result_valid, returncode=returncode, seconds=time.monotonic() - begin
        )
        status_file.write_text(json.dumps(status, indent=2), encoding="utf-8")
        statuses.append(status)
        save_summary()
        print(f"[{index + 1}/{len(jobs)}] {'PASS' if status['passed'] else 'FAIL'} {name}", flush=True)
        # Do not schedule more NPU work after a failed/timeout child: inspect its log first.
        if not status["passed"]:
            return 1
    summary["completed"] = True
    summary["passed"] = all(status["passed"] for status in statuses)
    save_summary()
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

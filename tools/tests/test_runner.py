import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from registry import MODULES
from pytest_gate import check_backend
from adapters.lower_phy import parse_ofdm
from comparison import compare, compare_cpp
import cpp_runner
from records import fingerprint


class FrameworkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = "\n".join(
            f"{kind} [{i:2d}] N=512 err=1.25e-5 tol=2.00e-4 PASS"
            for kind in ("MOD", "DEM") for i in range(25))

    def test_ofdm_acceptance(self):
        stats = parse_ofdm(self.output)
        self.assertEqual(stats["passed"], 50)
        self.assertEqual(stats["max_abs_error"], 1.25e-5)
        self.assertEqual(parse_ofdm(self.output.replace("PASS", "FAIL", 1))["passed"], 49)

    def test_missing_or_duplicate_case(self):
        with self.assertRaises(ValueError):
            parse_ofdm(self.output.split("\n", 1)[1])
        with self.assertRaises(ValueError):
            parse_ofdm(self.output + "\n" + self.output.splitlines()[0])

    def test_gpu_fallback_fails(self):
        result = {}
        with self.assertRaisesRegex(RuntimeError, "Expected cupy"):
            check_backend(SimpleNamespace(__name__="numpy"), "cupy", result)
        self.assertEqual(result["backend"], "numpy")

    def test_fingerprint(self):
        a, b = self.root / "a", self.root / "b"
        a.write_bytes(b"one")
        b.write_bytes(b"two")
        expected = fingerprint(self.root, [a, b])
        self.assertEqual(expected, fingerprint(self.root, [b, a]))
        a.write_bytes(b"three")
        self.assertNotEqual(expected, fingerprint(self.root, [a, b]))

    def test_missing_projects_are_isolated_and_archived(self):
        shutil.copytree(TOOLS, self.root / "tools", ignore=shutil.ignore_patterns("build"))
        command = [sys.executable, "-B", str(self.root / "tools/run_tests.py"), "--no-bench"]
        for _ in range(2):
            self.assertEqual(subprocess.run(command, capture_output=True).returncode, 1)
        runs = list((self.root / "artifacts").iterdir())
        self.assertEqual(len(runs), 2)
        for run in runs:
            with (run / "summary.csv").open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["requested"] for row in rows], ["numpy", "cupy"] * len(MODULES))
            self.assertTrue(all(row["status"] == "FAIL" for row in rows))
            self.assertFalse((run / "comparison.csv").exists())
            for name in MODULES:
                result = json.loads((run / name / "results.json").read_text())
                self.assertTrue(result["error"])
                log = f"{name}/{name}-verification.log"
                for backend in ("CPU / NumPy", "GPU / CuPy"):
                    self.assertIn(backend, (run / log).read_text())
                self.assertIn(f"]({log})", (run / "report.md").read_text())


class PairTests(unittest.TestCase):
    def result(self, backend, ms):
        return dict(status="PASS", backend=backend, requested=backend, module="group3", run="test",
                    framework_sha256="f", source={"sha256": "s"}, vectors={"sha256": "v"},
                    options=dict(no_bench=False, warmup=1, repeats=1),
                    tests=dict(total=50, unit="vectors"),
                    timings=[dict(case="A", operation=op, input_sha256="x", shape=[1],
                                  parameters=[1], implementation="test",
                                  dtype="float32", ms=ms) for op in ("encode", "decode")])

    def setUp(self):
        self.cpu = self.result("numpy", 2)
        self.gpu = self.result("cupy", 1)
        self.cpp = self.result("cpp", 0.5)

    def test_three_way_ratios(self):
        self.cpp["timings"].reverse()
        for row in compare_cpp([self.cpu, self.gpu], self.cpp):
            self.assertEqual(row["cpp_over_numpy"], 0.25)
            self.assertEqual(row["cpp_over_cupy"], 0.5)
            self.assertEqual(row["speedup"], 2)
        row = compare_cpp([self.gpu], self.cpp)[0]
        self.assertIsNone(row["cpp_over_numpy"])
        self.assertIsNone(row["speedup"])
        self.assertEqual(row["cpp_over_cupy"], 0.5)

    def test_cpp_failures_suppress_ratios(self):
        for key, value in (("input_sha256", "other"), ("parameters", [2]), ("ms", 0)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                cpp = self.result("cpp", 1)
                cpp["timings"][0][key] = value
                compare_cpp([self.cpu, self.gpu], cpp)
        self.cpp["status"] = "FAIL"
        with self.assertRaisesRegex(ValueError, "failed"):
            compare_cpp([self.cpu, self.gpu], self.cpp)

    def test_missing_compiler(self):
        with patch.object(cpp_runner.shutil, "which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "g\\+\\+ not found"):
                cpp_runner.build("group3")

    def test_pairs_by_operation_and_keeps_slowdowns(self):
        self.gpu["timings"].reverse()
        self.gpu["timings"][0]["ms"] = 4
        self.assertEqual([row["speedup"] for row in compare(self.cpu, self.gpu)], [2, 0.5])

    def test_unmatched_inputs_fail(self):
        self.gpu["timings"][0]["input_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "input"):
            compare(self.cpu, self.gpu)

    def test_incomplete_or_duplicate_cases_fail(self):
        self.gpu["timings"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            compare(self.cpu, self.gpu)
        self.gpu["timings"] *= 2
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            compare(self.cpu, self.gpu)

    def test_no_bench_still_checks_vectors(self):
        for result in (self.cpu, self.gpu):
            result["options"]["no_bench"] = True
            del result["timings"]
        self.assertEqual(compare(self.cpu, self.gpu), [])
        self.cpu["vectors"]["sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "vectors"):
            compare(self.cpu, self.gpu)

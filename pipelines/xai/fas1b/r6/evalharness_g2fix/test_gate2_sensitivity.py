"""Test cho gate2_sensitivity.py (R6 P6 / Gate 2, việc 1). Không mạng, không API.

Chạy: cd pipelines/xai/fas1b/r6/evalharness_g2fix && ../../../../../../macadhd/.venv/bin/python -B -m unittest -v test_gate2_sensitivity
"""
import csv
import hashlib
import socket
import sys
import tempfile
import unittest
from pathlib import Path

def _no_network(*args, **kwargs):
    raise RuntimeError("socket bị chặn trong test")

socket.socket.connect = _no_network
socket.socket.connect_ex = _no_network

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

REAL_CSV = HERE.parents[1] / "out" / "eraser_per_case.csv"

HEADER = ["subject", "bucket", "n_cited", "comp", "comp_random", "suff", "suff_random", "p_pool"]


def _write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=HEADER, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _sample_rows(n=50):
    return [{"subject": f"{i:02d}", "bucket": "1", "n_cited": str(10 + i % 5), "comp": f"0.{i:04d}",
             "comp_random": f"0.1{i:03d}", "suff": f"-0.2{i:03d}", "suff_random": f"0.3{i:03d}", "p_pool": "0.5000"}
            for i in range(1, n + 1)]


class TestPolicyDefinition(unittest.TestCase):
    def test_policies_are_the_five_preregistered_and_in_order(self):
        import gate2_sensitivity as g2s
        self.assertEqual(g2s.POLICIES, ("median_ctrl", "mean_ctrl", "median_adhd", "zero", "resample"))

    def test_policies_match_gate2_core(self):
        import gate2_sensitivity as g2s
        from gate2_core import POLICIES
        self.assertEqual(tuple(g2s.POLICIES), tuple(POLICIES))


class TestSourceVerification(unittest.TestCase):
    def test_wrong_sha_prefix_is_refused(self):
        import gate2_sensitivity as g2s
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "eraser_per_case.csv"
            _write_csv(p, _sample_rows(3))
            with self.assertRaises(g2s.SourceError):
                g2s.load_source(p, expected_prefix="00000000")

    def test_right_sha_prefix_is_accepted(self):
        import gate2_sensitivity as g2s
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "eraser_per_case.csv"
            _write_csv(p, _sample_rows(3))
            sha = hashlib.sha1(p.read_bytes()).hexdigest()
            rows, full_sha = g2s.load_source(p, expected_prefix=sha[:8])
            self.assertEqual(full_sha, sha)
            self.assertEqual(len(rows), 3)


class TestRows(unittest.TestCase):
    def test_row_count_is_cases_times_policies(self):
        import gate2_sensitivity as g2s
        rows = g2s.build_rows(_sample_rows(50))
        self.assertEqual(len(rows), 50 * 5)
        self.assertEqual({r["policy"] for r in rows}, set(g2s.POLICIES))
        self.assertEqual(len({r["subject"] for r in rows}), 50)

    def test_median_ctrl_copies_per_case_values_exactly(self):
        import gate2_sensitivity as g2s
        src = _sample_rows(4)
        rows = [r for r in g2s.build_rows(src) if r["policy"] == "median_ctrl"]
        for r, s in zip(rows, src):
            self.assertEqual(r["status"], "TÁI_DỰNG")
            self.assertEqual(r["comp_cited"], s["comp"])
            self.assertEqual(r["comp_random_mean"], s["comp_random"])
            self.assertEqual(r["suff_cited"], s["suff"])
            self.assertEqual(r["suff_random_mean"], s["suff_random"])
            self.assertEqual(r["p_pool"], s["p_pool"])

    def test_other_policies_are_not_fabricated(self):
        import gate2_sensitivity as g2s
        rows = [r for r in g2s.build_rows(_sample_rows(3)) if r["policy"] != "median_ctrl"]
        self.assertTrue(rows)
        for r in rows:
            self.assertEqual(r["status"], "KHÔNG_TÁI_DỰNG")
            for k in ("comp_cited", "comp_random_mean", "suff_cited", "suff_random_mean"):
                self.assertEqual(r[k], "NA", k)
            self.assertIn("per-case", r["reason"])

    def test_p_pool_is_policy_independent_and_copied(self):
        import gate2_sensitivity as g2s
        src = _sample_rows(3)
        for r in g2s.build_rows(src):
            self.assertEqual(r["p_pool"], src[int(r["subject"]) - 1]["p_pool"])

    def test_ood_ratio_is_na_for_every_policy(self):
        import gate2_sensitivity as g2s
        for r in g2s.build_rows(_sample_rows(2)):
            self.assertEqual(r["ood_ratio"], "NA")
            self.assertIn("train", r["reason"])


class TestWriteAndNoMetricChange(unittest.TestCase):
    def test_run_writes_tsv_and_leaves_source_untouched(self):
        import gate2_sensitivity as g2s
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "eraser_per_case.csv"
            _write_csv(src, _sample_rows(50))
            before = hashlib.sha1(src.read_bytes()).hexdigest()
            out = Path(d) / "out"
            summary = g2s.run(src, out, expected_prefix=before[:8])
            self.assertEqual(hashlib.sha1(src.read_bytes()).hexdigest(), before)
            tsv = (out / "gate2_sensitivity.tsv").read_text(encoding="utf8").splitlines()
            self.assertEqual(len(tsv), 1 + 50 * 5)
            self.assertEqual(tsv[0].split("\t"), g2s.COLUMNS)
            self.assertEqual(summary["n_rows"], 250)
            self.assertEqual(summary["per_policy"]["median_ctrl"]["n_reproduced"], 50)
            self.assertEqual(summary["per_policy"]["zero"]["n_reproduced"], 0)

    def test_tsv_is_deterministic(self):
        import gate2_sensitivity as g2s
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "eraser_per_case.csv"
            _write_csv(src, _sample_rows(10))
            sha = hashlib.sha1(src.read_bytes()).hexdigest()[:8]
            g2s.run(src, Path(d) / "a", expected_prefix=sha)
            g2s.run(src, Path(d) / "b", expected_prefix=sha)
            self.assertEqual((Path(d) / "a" / "gate2_sensitivity.tsv").read_bytes(),
                             (Path(d) / "b" / "gate2_sensitivity.tsv").read_bytes())


@unittest.skipUnless(REAL_CSV.exists(), "thiếu eraser_per_case.csv đóng băng")
class TestRealArtifact(unittest.TestCase):
    def test_real_frozen_csv_yields_250_rows_and_median_ctrl_equals_source(self):
        import gate2_sensitivity as g2s
        rows, sha = g2s.load_source(REAL_CSV, expected_prefix="0c9907ba")
        self.assertTrue(sha.startswith("0c9907ba"))
        out = g2s.build_rows(rows)
        self.assertEqual(len(out), 50 * 5)
        mc = [r for r in out if r["policy"] == "median_ctrl"]
        self.assertEqual(len(mc), 50)
        self.assertEqual([r["comp_cited"] for r in mc], [r["comp"] for r in rows])


if __name__ == "__main__":
    unittest.main()

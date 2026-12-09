"""Test cho eraser_policy_run.py (R6 P6 Gate 2, việc 1 bản đầy đủ). Không mạng, không API.

Chạy: cd pipelines/xai/fas1b/r6/evalharness_g2fix && /home/hvu6582/khoa_luan_tot_nghiep/macadhd/.venv/bin/python -B -m unittest -v test_eraser_policy
"""
import csv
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

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None


def _df():
    # label 0 = Ctrl (control), label 1 = off-ADHD; cột "a", "b"; "age" không dùng
    return pd.DataFrame({
        "label": [0, 0, 0, 1, 1, 1],
        "a": [1.0, 3.0, 5.0, 10.0, 20.0, 30.0],
        "b": [2.0, 4.0, float("nan"), 8.0, 6.0, 0.0],
    })


@unittest.skipIf(pd is None, "thiếu pandas")
class TestReplacementDefinitions(unittest.TestCase):
    def test_mean_ctrl_is_mean_of_label0(self):
        import eraser_policy_run as ep
        df = _df()
        ref = ep.make_ref("mean_ctrl")(df, None, ["a", "b"])
        self.assertAlmostEqual(ref["a"], 3.0)
        self.assertAlmostEqual(ref["b"], 3.0)  # NaN bị loại: (2+4)/2

    def test_median_adhd_is_median_of_label1(self):
        import eraser_policy_run as ep
        df = _df()
        ref = ep.make_ref("median_adhd")(df, None, ["a", "b"])
        self.assertEqual(ref["a"], 20.0)
        self.assertEqual(ref["b"], 6.0)

    def test_zero_is_zero(self):
        import eraser_policy_run as ep
        ref = ep.make_ref("zero")(_df(), None, ["a", "b"])
        self.assertEqual(ref, {"a": 0.0, "b": 0.0})

    def test_resample_draws_from_train_values_and_is_seeded(self):
        import eraser_policy_run as ep
        df = _df()
        r1 = ep.make_ref("resample")(df, None, ["a", "b"])
        r2 = ep.make_ref("resample")(df, None, ["a", "b"])
        self.assertEqual(r1, r2)
        self.assertIn(r1["a"], [1.0, 3.0, 5.0, 10.0, 20.0, 30.0])
        self.assertIn(r1["b"], [2.0, 4.0, 8.0, 6.0, 0.0])

    def test_median_ctrl_is_the_frozen_function(self):
        import eraser_policy_run as ep
        self.assertIsNone(ep.make_ref("median_ctrl"))

    def test_unknown_policy_refused(self):
        import eraser_policy_run as ep
        with self.assertRaises(ValueError):
            ep.make_ref("khong_co")


class TestSignFlipAndTable(unittest.TestCase):
    def test_sign_flip_uses_positive_vs_nonpositive(self):
        import eraser_policy_run as ep
        self.assertTrue(ep.sign_flip("0.1", "-0.2"))
        self.assertFalse(ep.sign_flip("0.1", "0.3"))
        self.assertFalse(ep.sign_flip("-0.1", "0.0"))   # 0 và âm cùng nhóm "không dương"
        self.assertTrue(ep.sign_flip("0.0", "0.2"))

    def _per_case(self, path, comp_values):
        cols = ["subject", "n_cited", "p_pool", "comp", "comp_random", "suff", "suff_random",
                "Pupillometry_comp", "Oculomotor_comp", "Behavioral_comp"]
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for i, c in enumerate(comp_values, 1):
                w.writerow({"subject": f"{i:02d}", "n_cited": "3", "p_pool": "0.5", "comp": c,
                            "comp_random": "0.01", "suff": "0.02", "suff_random": "0.03",
                            "Pupillometry_comp": c, "Oculomotor_comp": "0.0", "Behavioral_comp": c})

    def test_table_rows_and_flip_counts(self):
        import eraser_policy_run as ep
        with tempfile.TemporaryDirectory() as d:
            runs = {}
            vals_by_pol = {"median_ctrl": ["0.2", "0.1", "-0.1"], "mean_ctrl": ["0.2", "0.1", "-0.1"],
                           "median_adhd": ["0.2", "-0.5", "-0.1"], "zero": ["-0.3", "0.1", "-0.1"],
                           "resample": ["0.2", "0.1", "0.4"]}
            for pol in ep.POLICIES:
                sub = Path(d) / pol
                sub.mkdir()
                self._per_case(sub / "eraser_per_case.csv", vals_by_pol[pol])
                runs[pol] = sub
            summary = ep.build_table(runs, Path(d) / "out")
            lines = (Path(d) / "out" / "gate2_sensitivity.tsv").read_text(encoding="utf8").splitlines()
            self.assertEqual(lines[0].split("\t"), ep.COLUMNS)
            self.assertEqual(len(lines) - 1, 3 * 5)
            self.assertEqual(summary["per_policy"]["zero"]["flip_pooled"], 1)
            self.assertEqual(summary["per_policy"]["median_adhd"]["flip_pooled"], 1)
            self.assertEqual(summary["per_policy"]["mean_ctrl"]["flip_pooled"], 0)
            self.assertEqual(summary["per_policy"]["median_ctrl"]["flip_pooled"], 0)
            self.assertEqual(summary["per_policy"]["zero"]["n_rows"], 3)

    def test_missing_policy_refused(self):
        import eraser_policy_run as ep
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):
                ep.build_table({"median_ctrl": Path(d)}, Path(d) / "out")


class TestStatusColumn(unittest.TestCase):
    def test_status_values_are_real_per_policy(self):
        import eraser_policy_run as ep
        self.assertEqual(ep.STATUS["median_ctrl"], "OK_TAI_LAP_TRUNG_BYTE")
        for pol in ("mean_ctrl", "median_adhd", "zero", "resample"):
            self.assertEqual(ep.STATUS[pol], "CHAY_OFFLINE_THEO_CHINH_SACH")
        self.assertNotIn("CHẠY_LẠI_OFFLINE", ep.STATUS.values())


if __name__ == "__main__":
    unittest.main()

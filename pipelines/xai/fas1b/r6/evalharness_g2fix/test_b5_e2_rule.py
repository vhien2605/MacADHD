"""R6-P6 B5 (test trước mã): luật unavailable theo ca và E2 cho pilot. Không mạng, không API.
Luật (chốt orchestrator): ca không tái dựng được C hoặc seq -> unavailable kèm lý do; E2 chỉ tính trên ca có sidecar hợp lệ;
dưới 10 cặp hữu hiệu -> 'KHÔNG ĐỦ DỮ LIỆU'."""
import sys, unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b5_pilot_sidecar as B  # noqa: E402

PHASE_FEATURE = {"encoding": "pupil_tepr_encoding", "feedback": "choiphase_feedback"}


def _entry(eid, feature, reliance=None):
    e = {"id": eid, "feature": feature, "child": "1", "typical": "2 (x)", "comparison": "higher than 3 of 17"}
    if reliance is not None:
        e["model_reliance"] = reliance
    return e


def _rel(share):
    return f"about {100 * share:.0f}% of its contribution, pushing the score toward ADHD; ok"


class SeqCheckTests(unittest.TestCase):
    def test_match_is_available(self):
        pack = [_entry("E1", "pupil_tepr_encoding", _rel(0.34)), _entry("E2", "choiphase_feedback", _rel(0.25))]
        seq = [{"phase": "encoding", "share": 0.34}, {"phase": "feedback", "share": 0.25}]
        r = B.seq_check(pack, seq, PHASE_FEATURE)
        self.assertTrue(r["ok"], r)

    def test_share_mismatch_is_unavailable_with_reason(self):
        pack = [_entry("E1", "pupil_tepr_encoding", _rel(0.50)), _entry("E2", "choiphase_feedback", _rel(0.25))]
        seq = [{"phase": "encoding", "share": 0.34}, {"phase": "feedback", "share": 0.25}]
        r = B.seq_check(pack, seq, PHASE_FEATURE)
        self.assertFalse(r["ok"])
        self.assertIn("share", r["reason"])

    def test_missing_pilot_phase_is_unavailable(self):
        pack = [_entry("E1", "pupil_tepr_encoding", _rel(0.34))]
        seq = [{"phase": "encoding", "share": 0.34}, {"phase": "feedback", "share": 0.25}]
        r = B.seq_check(pack, seq, PHASE_FEATURE)
        self.assertFalse(r["ok"])

    def test_no_seq_on_both_sides_is_available(self):
        pack = [_entry("E1", "pupil_tepr_encoding")]
        r = B.seq_check(pack, [], PHASE_FEATURE)
        self.assertTrue(r["ok"], r)

    def test_extra_pilot_seq_without_frozen_is_unavailable(self):
        pack = [_entry("E1", "choiphase_feedback", _rel(0.25))]
        r = B.seq_check(pack, [], PHASE_FEATURE)
        self.assertFalse(r["ok"])


class CatalogueCheckTests(unittest.TestCase):
    def test_same_ids_and_features_available(self):
        pack = [_entry("E1", "pupil_tepr_encoding"), _entry("E2", "gaze_x")]
        C = {"E1": {"feature": "pupil_tepr_encoding"}, "E2": {"feature": "gaze_x"}}
        self.assertTrue(B.catalogue_check(pack, C)["ok"])

    def test_extra_or_mismatched_is_unavailable(self):
        pack = [_entry("E1", "pupil_tepr_encoding")]
        C = {"E1": {"feature": "other"}}
        self.assertFalse(B.catalogue_check(pack, C)["ok"])
        C2 = {"E1": {"feature": "pupil_tepr_encoding"}, "E9": {"feature": "x"}}
        self.assertFalse(B.catalogue_check(pack, C2)["ok"])


class E2RuleTests(unittest.TestCase):
    def test_invalid_sidecar_is_insufficient(self):
        self.assertEqual(B.e2_status(valid=False, n_e2_eligible=500), "KHÔNG ĐỦ DỮ LIỆU")

    def test_below_threshold_is_insufficient(self):
        self.assertEqual(B.e2_status(valid=True, n_e2_eligible=9), "KHÔNG ĐỦ DỮ LIỆU")

    def test_at_threshold_is_sufficient(self):
        self.assertNotEqual(B.e2_status(valid=True, n_e2_eligible=10), "KHÔNG ĐỦ DỮ LIỆU")


if __name__ == "__main__":
    unittest.main()

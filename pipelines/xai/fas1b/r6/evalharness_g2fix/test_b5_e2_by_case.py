"""R6-P6 B5: E2 đếm theo CA (không theo fact). Khai trước: 10 cặp hữu hiệu mỗi tập (dev split).
Ca hữu hiệu = ca có ít nhất một fact e2_eligible trong sidecar hợp lệ. Không gọi API, không mạng."""
import socket
import sys
import unittest
from pathlib import Path

def _no_network(*args, **kwargs):
    raise RuntimeError("socket bị chặn trong test")

socket.socket.connect = _no_network
socket.socket.connect_ex = _no_network

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b5_pilot_sidecar as B  # noqa: E402


def _f(case, idx, e2):
    return {"case_id": case, "fact_index": idx, "e2_eligible": e2, "fact_id": f"{case}-{idx}"}


class CountByCase(unittest.TestCase):
    def test_counts_cases_not_facts(self):
        facts = [_f("01", 0, True), _f("01", 1, True), _f("01", 2, True), _f("02", 0, False)]
        self.assertEqual(B.e2_case_count(facts), 1)      # 3 fact nhưng 1 ca
        self.assertEqual(B.e2_fact_count(facts), 3)

    def test_case_with_one_eligible_fact_counts(self):
        facts = [_f("01", 0, False), _f("01", 1, True), _f("02", 0, True)]
        self.assertEqual(B.e2_case_count(facts), 2)

    def test_no_eligible_facts(self):
        self.assertEqual(B.e2_case_count([_f("01", 0, False)]), 0)


class StatusByCase(unittest.TestCase):
    def test_nine_cases_insufficient(self):
        self.assertEqual(B.e2_status_cases(valid=True, n_cases=9), "KHÔNG ĐỦ DỮ LIỆU")

    def test_ten_cases_sufficient(self):
        self.assertEqual(B.e2_status_cases(valid=True, n_cases=10), "ĐỦ DỮ LIỆU")

    def test_invalid_sidecar_insufficient_regardless_of_cases(self):
        self.assertEqual(B.e2_status_cases(valid=False, n_cases=50), "KHÔNG ĐỦ DỮ LIỆU")


if __name__ == "__main__":
    unittest.main()


class VerdictInSidecarRows(unittest.TestCase):
    def test_rows_carry_verdict_index_and_join_key(self):
        annotated = [
            {"fact_id": "x1", "kind": "cite", "section": "observations", "idx": 0, "eid": "E1", "label": "S",
             "branch": None, "e2_eligible": False, "sentence_source": "llm", "attribution_status": "exact",
             "fact_source": "llm", "text": "t"},
            {"fact_id": "x2", "kind": "cite", "section": "against", "idx": 1, "eid": "E9", "label": "UK",
             "branch": None, "e2_eligible": False, "sentence_source": None, "attribution_status": "missing",
             "fact_source": None, "text": "u"},
        ]
        rows = B.sidecar_rows(annotated, case_id="01", arm="S1")
        self.assertEqual([r["fact_index"] for r in rows], [0, 1])
        self.assertEqual([r["verdict"] for r in rows], ["S", "UK"])
        self.assertEqual(rows[1]["section"], "against")
        self.assertNotIn("text", rows[0])


class BaselineStatus(unittest.TestCase):
    def test_baseline_without_provenance_or_verified_record_is_insufficient(self):
        self.assertEqual(B.baseline_e2_status(record_ok=False, provenance_cases=0, n_cases=20), "KHÔNG ĐỦ DỮ LIỆU")
        self.assertEqual(B.baseline_e2_status(record_ok=True, provenance_cases=0, n_cases=20), "KHÔNG ĐỦ DỮ LIỆU")
        self.assertEqual(B.baseline_e2_status(record_ok=True, provenance_cases=31, n_cases=9), "KHÔNG ĐỦ DỮ LIỆU")
        self.assertEqual(B.baseline_e2_status(record_ok=True, provenance_cases=31, n_cases=10), "ĐỦ DỮ LIỆU")

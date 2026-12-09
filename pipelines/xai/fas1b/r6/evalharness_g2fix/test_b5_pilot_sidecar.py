"""Test cho b5_pilot_sidecar.py (R6 P6 B5 bản nối pilot). Không mạng, không API, không sửa run record.

Chạy: cd pipelines/xai/fas1b/r6/evalharness_g2fix && /home/hvu6582/khoa_luan_tot_nghiep/macadhd/.venv/bin/python -B -m unittest -v test_b5_pilot_sidecar
"""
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


def _annotated():
    return [
        {"fact_id": "a" * 40, "kind": "link", "branch": None, "e2_eligible": True,
         "sentence_source": "llm", "attribution_status": "exact", "fact_source": "llm", "text": "x"},
        {"fact_id": "b" * 40, "kind": "direction", "branch": "rank", "e2_eligible": False,
         "sentence_source": "code", "attribution_status": "exact", "fact_source": "code", "text": "y"},
        {"fact_id": "c" * 40, "kind": "cite", "branch": None, "e2_eligible": False,
         "sentence_source": None, "attribution_status": "missing", "fact_source": None, "text": "z"},
    ]


class TestSidecarRows(unittest.TestCase):
    def test_rows_keep_contract_fields_and_add_case_and_arm(self):
        import b5_pilot_sidecar as bp
        out = bp.sidecar_rows(_annotated(), case_id="01", arm="S1")
        self.assertEqual(len(out), 3)
        for r in out:
            self.assertEqual(r["case_id"], "01")
            self.assertEqual(r["arm"], "S1")
            for k in ("fact_id", "branch", "e2_eligible", "sentence_source", "attribution_status", "fact_source"):
                self.assertIn(k, r)
        self.assertIs(out[0]["e2_eligible"], True)
        self.assertNotIn("text", out[0])  # không đưa văn bản vào sidecar

    def test_invalid_branch_is_refused_by_sidecar_contract(self):
        import b5_pilot_sidecar as bp
        from pipelines.xai.fas1b.r6.evalharness_g2fix import fact_sidecar as fs
        rows = _annotated()
        rows[0]["branch"] = "bogus"
        with self.assertRaises(fs.SidecarError):
            bp.build_arm_sidecar(rows, run_jsonl=None, out_path=None)  # kiểm trước khi đọc run record


class TestArmBuildAndVerify(unittest.TestCase):
    def _run(self, d, stage="s1"):
        import json, hashlib
        body = [json.dumps({"ev": "run_header"}) + "\n", json.dumps({"ev": "case_begin", "case_id": "01"}) + "\n",
                json.dumps({"ev": "stage", "text": stage}) + "\n", json.dumps({"ev": "case_end", "case_id": "01"}) + "\n"]
        before = "".join(body).encode("utf8")
        end = json.dumps({"ev": "run_end", "events_sha1": hashlib.sha1(before).hexdigest()}) + "\n"
        p = Path(d) / "run.jsonl"
        p.write_bytes(before + end.encode("utf8"))
        return p

    def test_build_then_verify_roundtrip_and_counts(self):
        import b5_pilot_sidecar as bp
        with tempfile.TemporaryDirectory() as d:
            run = self._run(d)
            out = Path(d) / "fact_sidecar_S1.json"
            rows = bp.sidecar_rows(_annotated(), case_id="01", arm="S1")
            res = bp.build_arm_sidecar(rows, run_jsonl=run, out_path=out)
            self.assertEqual(res["n_facts"], 3)
            self.assertEqual(res["n_e2_eligible"], 1)
            v = bp.verify_arm_sidecar(out, run)
            self.assertTrue(v["valid"])
            self.assertEqual(v["n_facts"], 3)

    def test_changed_run_record_fails_closed_in_verify(self):
        import b5_pilot_sidecar as bp
        with tempfile.TemporaryDirectory() as d:
            run = self._run(d)
            out = Path(d) / "fact_sidecar_S1.json"
            bp.build_arm_sidecar(bp.sidecar_rows(_annotated(), case_id="01", arm="S1"), run_jsonl=run, out_path=out)
            run.write_bytes(run.read_bytes().replace(b'"text": "s1"', b'"text": "s9"'))
            v = bp.verify_arm_sidecar(out, run)
            self.assertFalse(v["valid"])
            self.assertIn("seal", v["reason"])

    def test_missing_sidecar_is_invalid(self):
        import b5_pilot_sidecar as bp
        with tempfile.TemporaryDirectory() as d:
            run = self._run(d)
            v = bp.verify_arm_sidecar(Path(d) / "khong_co.json", run)
            self.assertFalse(v["valid"])


class TestRebuildComparison(unittest.TestCase):
    def _setup(self, d):
        import json, hashlib
        import b5_pilot_sidecar as bp
        body = [json.dumps({"ev": "run_header"}) + "\n", json.dumps({"ev": "case_begin", "case_id": "01"}) + "\n",
                json.dumps({"ev": "stage", "text": "s1"}) + "\n", json.dumps({"ev": "case_end", "case_id": "01"}) + "\n"]
        before = "".join(body).encode("utf8")
        run = Path(d) / "run.jsonl"
        run.write_bytes(before + (json.dumps({"ev": "run_end", "events_sha1": hashlib.sha1(before).hexdigest()}) + "\n").encode("utf8"))
        out = Path(d) / "fact_sidecar_S1.json"
        rows = bp.sidecar_rows(_annotated(), case_id="01", arm="S1")
        bp.build_arm_sidecar(rows, run_jsonl=run, out_path=out)
        return bp, run, out, rows

    def test_c_rebuilt_rows_match_original(self):
        with tempfile.TemporaryDirectory() as d:
            bp, run, out, rows = self._setup(d)
            r = bp.matches_rebuild(out, rows, run)
            self.assertTrue(r["valid"]); self.assertTrue(r["rebuild_match"])

    def test_a_edited_e2_in_sidecar_detected_against_rebuild(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            bp, run, out, rows = self._setup(d)
            doc = json.loads(out.read_text(encoding="utf8"))
            doc["facts"][0]["e2_eligible"] = not doc["facts"][0]["e2_eligible"]
            out.write_text(json.dumps(doc), encoding="utf8")
            r = bp.matches_rebuild(out, rows, run)
            self.assertFalse(r["valid"])

    def test_b_rebuild_with_one_fact_fewer_detected(self):
        with tempfile.TemporaryDirectory() as d:
            bp, run, out, rows = self._setup(d)
            r = bp.matches_rebuild(out, rows[:-1], run)
            self.assertFalse(r["valid"])
            self.assertFalse(r["rebuild_match"])


if __name__ == "__main__":
    unittest.main()

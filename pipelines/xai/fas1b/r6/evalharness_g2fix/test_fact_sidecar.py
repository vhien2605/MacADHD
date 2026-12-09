"""Test cho fact_sidecar.py (R6 P6 B5, việc 2). Không mạng, không API, không sửa runrec.py.

Chạy: cd pipelines/xai/fas1b/r6/evalharness_g2fix && /home/hvu6582/khoa_luan_tot_nghiep/macadhd/.venv/bin/python -B -m unittest -v test_fact_sidecar
"""
import hashlib
import json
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


def _sealed_run(directory, stage_text="s1"):
    """run.jsonl tối thiểu: header, case_begin, stage, case_end, run_end có events_sha1 = sha1(byte các dòng trước run_end)."""
    body = [
        json.dumps({"ev": "run_header", "schema": "test"}) + "\n",
        json.dumps({"ev": "case_begin", "case_id": "01"}) + "\n",
        json.dumps({"ev": "stage", "text": stage_text}) + "\n",
        json.dumps({"ev": "case_end", "case_id": "01"}) + "\n",
    ]
    data_before = "".join(body).encode("utf8")
    end = json.dumps({"ev": "run_end", "events_sha1": hashlib.sha1(data_before).hexdigest(), "n_cases": 1}) + "\n"
    Path(directory).mkdir(parents=True, exist_ok=True)
    p = Path(directory) / "run.jsonl"
    p.write_bytes(data_before + end.encode("utf8"))
    return p


def _facts():
    return [
        {"fact_id": "f1", "branch": "word", "e2_eligible": True, "sentence_source": "llm"},
        {"fact_id": "f2", "branch": "rank", "e2_eligible": False, "sentence_source": "code"},
        {"fact_id": "f3", "branch": None, "e2_eligible": False, "sentence_source": None},
    ]


class TestSidecarMatches(unittest.TestCase):
    def test_a_matching_run_record_is_valid(self):
        import fact_sidecar as fs
        with tempfile.TemporaryDirectory() as d:
            run = _sealed_run(d)
            side = Path(d) / "fact_sidecar.json"
            doc = fs.build_sidecar(run, _facts(), side)
            self.assertEqual(doc["schema"], fs.SCHEMA)
            self.assertEqual(doc["n_facts"], 3)
            self.assertTrue(fs.is_valid(side, run))
            self.assertEqual(fs.verify_sidecar(side, run), _facts())

    def test_pin_is_the_run_end_events_sha1(self):
        import fact_sidecar as fs
        with tempfile.TemporaryDirectory() as d:
            run = _sealed_run(d)
            side = Path(d) / "fact_sidecar.json"
            fs.build_sidecar(run, _facts(), side)
            pinned = json.loads(side.read_text(encoding="utf8"))["events_sha1"]
            footer = json.loads(run.read_bytes().splitlines()[-1])
            self.assertEqual(pinned, footer["events_sha1"])

    def test_invalid_fact_value_is_refused_at_build(self):
        import fact_sidecar as fs
        with tempfile.TemporaryDirectory() as d:
            run = _sealed_run(d)
            bad = [{"fact_id": "f1", "branch": "bogus", "e2_eligible": True, "sentence_source": "llm"}]
            with self.assertRaises(fs.SidecarError):
                fs.build_sidecar(run, bad, Path(d) / "s.json")
            bad2 = [{"fact_id": "f1", "branch": "word", "e2_eligible": "yes", "sentence_source": "llm"}]
            with self.assertRaises(fs.SidecarError):
                fs.build_sidecar(run, bad2, Path(d) / "s.json")


class TestRunRecordChanged(unittest.TestCase):
    def test_b1_edited_stage_without_reseal_fails_closed(self):
        import fact_sidecar as fs
        with tempfile.TemporaryDirectory() as d:
            run = _sealed_run(d)
            side = Path(d) / "fact_sidecar.json"
            fs.build_sidecar(run, _facts(), side)
            run.write_bytes(run.read_bytes().replace(b'"text": "s1"', b'"text": "s2"'))
            self.assertFalse(fs.is_valid(side, run))
            with self.assertRaises(fs.SidecarError):
                fs.verify_sidecar(side, run)

    def test_b2_run_record_resealed_differently_fails_closed(self):
        import fact_sidecar as fs
        with tempfile.TemporaryDirectory() as d:
            run = _sealed_run(d)
            side = Path(d) / "fact_sidecar.json"
            fs.build_sidecar(run, _facts(), side)
            new_run = _sealed_run(Path(d) / "other", stage_text="khac")
            run.write_bytes(new_run.read_bytes())
            self.assertFalse(fs.is_valid(side, run))
            with self.assertRaises(fs.SidecarError):
                fs.verify_sidecar(side, run)

    def test_b3_truncated_run_record_without_run_end_fails_closed(self):
        import fact_sidecar as fs
        with tempfile.TemporaryDirectory() as d:
            run = _sealed_run(d)
            side = Path(d) / "fact_sidecar.json"
            fs.build_sidecar(run, _facts(), side)
            run.write_bytes(b"".join(run.read_bytes().splitlines(keepends=True)[:-1]))
            self.assertFalse(fs.is_valid(side, run))


class TestMissingSidecar(unittest.TestCase):
    def test_c_missing_sidecar_fails_closed(self):
        import fact_sidecar as fs
        with tempfile.TemporaryDirectory() as d:
            run = _sealed_run(d)
            missing = Path(d) / "absent.json"
            self.assertFalse(fs.is_valid(missing, run))
            with self.assertRaises(fs.SidecarError):
                fs.verify_sidecar(missing, run)

    def test_sidecar_with_wrong_schema_fails_closed(self):
        import fact_sidecar as fs
        with tempfile.TemporaryDirectory() as d:
            run = _sealed_run(d)
            side = Path(d) / "fact_sidecar.json"
            fs.build_sidecar(run, _facts(), side)
            doc = json.loads(side.read_text(encoding="utf8"))
            doc["schema"] = "khac/v9"
            side.write_text(json.dumps(doc), encoding="utf8")
            self.assertFalse(fs.is_valid(side, run))


class TestContentHash(unittest.TestCase):
    def _built(self, d):
        import fact_sidecar as fs
        run = _sealed_run(d)
        side = Path(d) / "fact_sidecar.json"
        fs.build_sidecar(run, _facts(), side)
        return fs, run, side

    def test_c_original_sidecar_is_valid(self):
        with tempfile.TemporaryDirectory() as d:
            fs, run, side = self._built(d)
            self.assertTrue(fs.is_valid(side, run))

    def test_a_edited_e2_eligible_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            fs, run, side = self._built(d)
            doc = json.loads(side.read_text(encoding="utf8"))
            doc["facts"][0]["e2_eligible"] = False  # sửa một trường, giữ n_e2_eligible như cũ
            side.write_text(json.dumps(doc), encoding="utf8")
            self.assertFalse(fs.is_valid(side, run))
            with self.assertRaises(fs.SidecarError):
                fs.verify_sidecar(side, run)

    def test_b_deleted_fact_fails_closed_even_if_counts_are_fixed_up(self):
        with tempfile.TemporaryDirectory() as d:
            fs, run, side = self._built(d)
            doc = json.loads(side.read_text(encoding="utf8"))
            del doc["facts"][1]
            doc["n_facts"] = len(doc["facts"])
            doc["n_e2_eligible"] = sum(f["e2_eligible"] for f in doc["facts"])
            side.write_text(json.dumps(doc), encoding="utf8")
            self.assertFalse(fs.is_valid(side, run))

    def test_missing_content_hash_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            fs, run, side = self._built(d)
            doc = json.loads(side.read_text(encoding="utf8"))
            del doc["facts_sha1"]
            side.write_text(json.dumps(doc), encoding="utf8")
            self.assertFalse(fs.is_valid(side, run))


if __name__ == "__main__":
    unittest.main()

"""R6 v7 repair tests (written BEFORE the implementation: red, then green).

Oracles are test-owned: the expected move-only reference and the expected slot-removed
text are computed here by plain string/dict operations, not by production helpers.
No network: socket connect is patched to fail in every test.
Run from the project root:
  macadhd/.venv/bin/python -B -m unittest pipelines.xai.fas1b.r6.reporter_v7_repair.tests.test_repair_v7 -v
"""
import copy
import json
import socket
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[6]
R6 = ROOT / "pipelines/xai/fas1b/r6"
PREFIX = "pipelines.xai.fas1b.r6.reporter_v7_repair"
FOUR = ("integrated_rationale", "uncertainty_note", "recommendation", "intervention_suggestions")
S1_RUN = ROOT / "reports/R6_P4_pilot_v2_live_20261201/S1"
PACKS = R6 / "p4/packs_v51_4e1a97cf.json"
A8_IDENTITY = ROOT / "coord/r6_g2fix_release_identity_A8_20261201.json"


def ref_move(draft):
    """Test-owned move-only oracle: the four top-level fields are moved out of claims, nothing else changes."""
    out = copy.deepcopy(draft)
    for name in FOUR:
        out[name] = out["claims"].pop(name)
    return out


def ref_slot_text(text, tokens):
    """Test-owned oracle: remove only the unavailable placeholder tokens (with one leading space)."""
    for tok in tokens:
        text = text.replace(" " + tok, "")
    return text


def load_draft_case02():
    events = [json.loads(x) for x in (S1_RUN / "run.jsonl").read_text().splitlines()]
    raw = [e for e in events if e.get("stage") == "raw" and e.get("case_id") == "02"]
    assert len(raw) == 1
    blob = (S1_RUN / "blobs" / raw[0]["parsed_blob"]).read_bytes()
    return json.loads(blob)


def load_case(cid):
    packs = json.loads(PACKS.read_text())
    item = packs[cid]
    return copy.deepcopy(item["board"]), copy.deepcopy(item["pack"])


class Scripted:
    """Declared fake LLM: replies in order; any extra call is a test failure."""
    is_fake = True
    last_meta = {}

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete_json(self, system, user, max_tokens):
        self.calls.append((system, user))
        if not self.replies:
            raise AssertionError("unscripted LLM call #%d" % len(self.calls))
        return copy.deepcopy(self.replies.pop(0))


class NoNetwork(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(socket.socket, "connect",
                                    side_effect=AssertionError("network call in offline test"))
        patcher.start()
        self.addCleanup(patcher.stop)


class SchemaMoveUnit(NoNetwork):
    def setUp(self):
        super().setUp()
        from importlib import import_module
        self.p = import_module(PREFIX + ".reporter_v7.pipeline")

    def test_needed_only_when_fields_sit_inside_claims(self):
        draft = load_draft_case02()
        self.assertTrue(self.p.schema_move_needed(draft))
        good = ref_move(draft)
        self.assertFalse(self.p.schema_move_needed(good))

    def test_reference_matches_test_owned_oracle(self):
        draft = load_draft_case02()
        self.assertEqual(self.p.schema_move_reference(draft), ref_move(draft))

    def test_verify_accepts_exact_move_only_and_rejects_any_change(self):
        draft = load_draft_case02()
        self.assertTrue(self.p.verify_schema_move(draft, ref_move(draft)))
        bad_word = ref_move(draft)
        bad_word["uncertainty_note"] = bad_word["uncertainty_note"] + " extra"
        self.assertFalse(self.p.verify_schema_move(draft, bad_word))
        bad_claim = ref_move(draft)
        first = sorted(bad_claim["claims"])[0]
        bad_claim["claims"][first]["text"] += " x"
        self.assertFalse(self.p.verify_schema_move(draft, bad_claim))
        self.assertFalse(self.p.verify_schema_move(draft, None))


class SlotRepairUnit(NoNetwork):
    def setUp(self):
        super().setUp()
        from importlib import import_module
        self.p = import_module(PREFIX + ".reporter_v7.pipeline")
        from importlib import import_module as im
        self.render = im(PREFIX + ".reporter_v7.render")
        self.pack_mod = im(PREFIX + ".reporter_v7.pack")
        _, pack = load_case("02")
        self.items = {i.id: i for i in self.pack_mod.items_from_dicts(pack)}

    def test_targets_only_missing_value_slots_of_codes_in_unit(self):
        text = "Errors come in clusters {E14.child} {E14.typical} {E14.rank} [E14]."
        tokens = self.p.unavailable_slots(text, ["E14"], self.items)
        self.assertEqual(tokens, ["{E14.child}", "{E14.typical}"])
        # Available slot and unknown slot are not targets of this repair.
        self.assertEqual(self.p.unavailable_slots("Value {E14.rank} [E14].", ["E14"], self.items), [])
        self.assertEqual(self.p.unavailable_slots("Value {E14.foo} [E14].", ["E14"], self.items), [])

    def test_verify_exact_removal_only(self):
        text = "Errors come in clusters {E14.child} {E14.typical} {E14.rank} [E14]."
        tokens = ["{E14.child}", "{E14.typical}"]
        expected = ref_slot_text(text, tokens)
        self.assertEqual(expected, "Errors come in clusters {E14.rank} [E14].")
        ok = {"direction": "higher", "text": expected}
        self.assertTrue(self.p.verify_slot_repair(text, "higher", tokens, ok))
        self.assertFalse(self.p.verify_slot_repair(text, "higher", tokens,
                                                   {"direction": "higher", "text": expected + " more"}))
        self.assertFalse(self.p.verify_slot_repair(text, "higher", tokens,
                                                   {"direction": "lower", "text": expected}))
        self.assertFalse(self.p.verify_slot_repair(text, "higher", tokens,
                                                   {"direction": "higher", "text": "Errors come in clusters {E14.rank} [E14]. "
                                                    "{E14.child}"}))
        self.assertFalse(self.p.verify_slot_repair(text, "higher", tokens, None))


class PipelineIntegration(NoNetwork):
    """Case 02 (real frozen pack and board, real raw draft from the S1 pilot)."""

    def setUp(self):
        super().setUp()
        from importlib import import_module
        self.p = import_module(PREFIX + ".reporter_v7.pipeline")
        self.res_mod = import_module(PREFIX + ".reporter_v7.resources")
        self.spec_mod = import_module(PREFIX + ".reporter_v7.spec_loader")
        info = json.loads(A8_IDENTITY.read_text())["spec"]
        self.spec = self.spec_mod.Spec(ROOT / info["base"]["path"],
                                       addenda=[ROOT / e["path"] for e in info["addenda"]],
                                       fix_docs=[ROOT / e["path"] for e in info["fix_docs"]])
        self.res = self.res_mod.load_v51_constants()
        self.board, self.pack = load_case("02")
        self.draft = load_draft_case02()
        self.u4 = self.draft["claims"]["U4"]
        self.u4_fixed = ref_slot_text(self.u4["text"], ["{E14.child}", "{E14.typical}"])

    def run_case(self, arm, replies):
        fake = Scripted(replies)
        cfg = self.p.Config(arm=arm, model="offline-scripted")
        runner = self.p.CaseRunner(self.spec, self.res, cfg, fake, None)
        out = runner.run("02", copy.deepcopy(self.board), copy.deepcopy(self.pack))
        return out, fake, runner

    def stage(self, out, name_prefix):
        return [s for s in out["record"]["stages"] if s["stage"].startswith(name_prefix)]

    def test_both_repairs_accept_and_case_is_llm_only_arm_s1(self):
        replies = [self.draft, ref_move(self.draft),
                   {"direction": self.u4["direction"], "text": self.u4_fixed}]
        out, fake, _ = self.run_case("S1", replies)
        self.assertEqual(len(fake.calls), 3)
        self.assertEqual(self.stage(out, "schema_repair")[0]["decision"], "repair_accept")
        self.assertEqual(self.stage(out, "slot_repair")[0]["decision"], "repair_accept")
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["record"]["final"]["source"], "llm")

    def test_both_repairs_accept_and_case_is_llm_only_arm_s3(self):
        replies = [self.draft, ref_move(self.draft),
                   {"direction": self.u4["direction"], "text": self.u4_fixed}]
        out, fake, _ = self.run_case("S3", replies)
        self.assertEqual(len(fake.calls), 3)
        self.assertEqual(out["record"]["final"]["source"], "llm")

    def test_rejected_schema_repair_keeps_draft_and_is_recorded(self):
        altered = ref_move(self.draft)
        altered["recommendation"] = altered["recommendation"] + " x"
        replies = [self.draft, altered, {"direction": self.u4["direction"], "text": self.u4_fixed}]
        out, fake, _ = self.run_case("S1", replies)
        self.assertEqual(self.stage(out, "schema_repair")[0]["decision"], "repair_reject")
        self.assertEqual(out["record"]["final"]["source"], "template_full")
        self.assertEqual(len(fake.calls), 3)

    def test_rejected_slot_repair_leaves_blocking_error_and_falls_back(self):
        bad = {"direction": self.u4["direction"], "text": self.u4_fixed + " extra"}
        replies = [self.draft, ref_move(self.draft), bad]
        out, fake, _ = self.run_case("S1", replies)
        self.assertEqual(self.stage(out, "slot_repair")[0]["decision"], "repair_reject")
        self.assertEqual(out["record"]["final"]["source"], "template_full")
        self.assertEqual(len(fake.calls), 3)


if __name__ == "__main__":
    unittest.main()

"""Pinned, finite interpretation of draft5 + addenda 1..5 + technical fix docs.

Pure stdlib/contract only: safe for the verifier to lazy-import.
"""
from copy import deepcopy
from dataclasses import asdict, is_dataclass
import json
from pathlib import Path

from pipelines.xai.fas1b.r6.g2fix_contract.canonical import sha1_bytes, sha1_obj

ROOT = Path(__file__).resolve().parents[6]
BASE = ROOT / "pipelines/xai/fas1b/r6/spec"
SPEC_NAME = "reporter_spec_v6_draft5.json"
ADD_NAMES = [f"reporter_spec_v6_draft5_addendum{i}.json" for i in range(1, 6)]
DOC_NAMES = ["R6_G2_FIX_PREREG_CODEX_20261201.md",
             "R6_G2_FIX_INTERFACE_CODEX_20261201.md",
             "R6_G2_FIX_INTERFACE_ADDENDUM1_CODEX_20261201.md"]
PINS = {
    SPEC_NAME: "67fb02e450ed93386b170f13b2ad4a1fadb31f23",
    **dict(zip(ADD_NAMES, (
        "6a4f776e4d1983aed79066889ca216f46b056f14",
        "6fb27fe6d2b4d808d5b7dc1802d1da47c44b004f",
        "7de9ed8c7d06b51828197072b55d15318f5537be",
        "88229a9b1b941cc58fd7bc4fe1b8cec4b61c3359",
        "3555da6578ff596105e7fdef9958c43efaa4ea97"))),
    **dict(zip(DOC_NAMES, (
        "b5b337a2ab26224146774b357fa2c5c287561be4",
        "2417f5b1fd2e0a1d6a916ab63b41529b5e08cea0",
        "563f362e54629cd1640e13ad22ac214e8536e71d"))),
}
DECISIONS = {
    "f3_strip": "reference_r6_f3", "f3_multicode": "all_cited_codes",
    "extra_stages": ["contract_repair_k"],
    "extra_decisions": ["loop_detected", "code_error"], "no_call_fields": "present_null",
    "evaluator_pack": "c67e7e1f67a04bfd704aa9e4bba372382f12d95f",
    "evaluator_specialist": "be42c512231e87bf9937203d41d8c45949fa13eb",
    "loop_scope": "case", "code_error_delivery": "none",
    "force_repeat_retry": "declared_fake_only",
    "record_schema": "r6-g2fix-record-v1", "hash_contract": "r6-g2fix-json-v1",
}


def _relative(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        # Synthetic fixtures are deliberately outside project root; their path
        # is diagnostic, never an absolute host path in effective identity.
        return path.name


class Spec:
    def __init__(self, path, overlay_path=None, *, addenda=None, fix_docs=None,
                 test_mode=False, expected_hashes=None):
        if type(test_mode) is not bool:
            raise TypeError("test_mode must be bool")
        self.test_mode = test_mode
        self.path = Path(path).resolve()
        self.addenda_paths = [Path(p).resolve() for p in
                              (addenda if addenda is not None else
                               [self.path.parent / name for name in ADD_NAMES])]
        self.fix_docs = [Path(p).resolve() for p in
                         (fix_docs if fix_docs is not None else
                          [ROOT / "coord" / name for name in DOC_NAMES])]
        if self.path.name != SPEC_NAME or \
                [p.name for p in self.addenda_paths] != ADD_NAMES or \
                [p.name for p in self.fix_docs] != DOC_NAMES:
            raise ValueError("require exact ordered draft5 + addenda1..5 + three fix docs")
        paths = [self.path, *self.addenda_paths, *self.fix_docs]
        if len(set(paths)) != len(paths):
            raise ValueError("duplicate spec source")
        supplied = {str(Path(p).resolve()): h for p, h in (expected_hashes or {}).items()}
        if test_mode and not supplied:
            raise ValueError("test_mode requires independently supplied expected_hashes")
        self.source_hashes = {}
        raw = {}
        for p in paths:
            data = p.read_bytes()
            expected = supplied.get(str(p)) if test_mode else PINS[p.name]
            if not isinstance(expected, str) or sha1_bytes(data) != expected:
                raise ValueError("spec source pin mismatch: " + _relative(p))
            if not test_mode and str(p) in supplied and supplied[str(p)] != expected:
                raise ValueError("expected_hashes cannot override release authority")
            if not test_mode:
                canonical_path = (ROOT / "coord" / p.name if p.name in DOC_NAMES
                                  else BASE / p.name).resolve()
                if p != canonical_path:
                    raise ValueError("release source origin mismatch: " + p.name)
            self.source_hashes[_relative(p)] = expected
            raw[p] = data
        self.data = json.loads(raw[self.path])
        additions = [json.loads(raw[p]) for p in self.addenda_paths]
        if [v.get("addendum") for v in additions] != list(range(1, 6)):
            raise ValueError("addenda semantic identity/order mismatch")
        self.sha1 = sha1_bytes(raw[self.path])
        self.overlay_path = Path(overlay_path).resolve() if overlay_path else None
        overlay = json.loads(self.overlay_path.read_bytes()) if self.overlay_path else {}
        if overlay != {}:
            raise ValueError("nonempty overlays/unknown overrides are not authorized")
        self.overlay_sha1 = sha1_obj(overlay)
        self.overlay = deepcopy(self.data["resources"])
        values = self.data["resources"]["values"]
        rounds = self.data["retry"]["max_rounds_per_unit"]["value"]
        if rounds != values["max_rounds_per_unit_default"]:
            raise ValueError("conflicting retry defaults in spec sources")
        defaults = dict(max_rounds=rounds, max_tokens=values["max_tokens"],
                        contract_repair_rounds=values["contract_repair_rounds"],
                        seen_scope="case", force_repeat_retry=False)
        for key in ("max_rounds", "max_tokens", "contract_repair_rounds"):
            if type(defaults[key]) is not int or defaults[key] < (1 if key == "max_tokens" else 0):
                raise ValueError("invalid budget default: " + key)
        self.effective = dict(base=deepcopy(self.data), addenda=deepcopy(additions),
                              config_defaults=defaults, decisions=deepcopy(DECISIONS))
        self.effective_sha1 = sha1_obj(self.effective)
        fix = _relative(self.fix_docs[-1])
        self.decision_origins = {
            "decisions." + key: {"path": fix, "key": "§1.3/" + key}
            for key in DECISIONS}
        for key in defaults:
            self.decision_origins["config_defaults." + key] = {
                "path": _relative(self.path) if key in ("max_rounds", "max_tokens",
                                                       "contract_repair_rounds") else fix,
                "key": ("retry.max_rounds_per_unit.value" if key == "max_rounds"
                        else "resources.values." + key if key in
                        ("max_tokens", "contract_repair_rounds") else "§1.3/" + key)}

    def resolve_config(self, config):
        fields = asdict(config) if is_dataclass(config) else dict(config)
        override = fields.get("test_override", False)
        if type(override) is not bool or (override and not self.test_mode):
            raise ValueError("test_override requires a synthetic spec")
        defaults = self.effective["config_defaults"]
        result = dict(fields)
        for key in ("max_rounds", "max_tokens", "seen_scope"):
            value = fields.get(key)
            if value is None:
                value = defaults[key]
            if value != defaults[key] and not override:
                raise ValueError("explicit config disagrees with spec: " + key)
            result[key] = value
        for key in ("max_rounds", "max_tokens"):
            if type(result[key]) is not int or result[key] < (1 if key == "max_tokens" else 0):
                raise ValueError("invalid budget: " + key)
        if result["seen_scope"] not in ("case", "run"):
            raise ValueError("invalid seen_scope")
        if fields.get("arm", "S3") not in ("S1a", "S1", "S2", "S3"):
            raise ValueError("unknown arm")
        for key in ("force_repeat_retry", "test_override"):
            if type(fields.get(key, False)) is not bool:
                raise ValueError("guard flags must be bool")
        result["contract_repair_rounds"] = defaults["contract_repair_rounds"]
        return result

    def rules(self):
        return {r["id"]: r for r in self.data["rules"]}

    def prompt_lines(self):
        return {line["id"]: line for line in self.data["prompt"]["lines"]}

    def param(self, rule_id, key, default=None):
        return self.rules().get(rule_id, {}).get("params", {}).get(key, default)

    @property
    def sem(self):
        return self.data["semantics"]

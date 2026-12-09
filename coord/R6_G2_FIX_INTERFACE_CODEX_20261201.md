# R6-G2 FIX — INTERFACE v1 cho test độc lập trước mã

- Written_at: **2026-12-01T18:57:28+07:00** (`date --iso-8601=seconds`).
- Finalized_at: **2026-12-01T19:02:31+07:00** (`date --iso-8601=seconds`).
- Trạng thái mọi API mới dưới đây: **DỰ KIẾN/CHƯA CÀI**. Đây là hợp đồng để hai dev viết test trước; không là mô tả mã đã tồn tại.
- Khai trước đi kèm: `coord/R6_G2_FIX_PREREG_CODEX_20261201.md`. Bất biến và ma trận R1–R5 của tệp đó bắt buộc.
- Base tương đối B = `pipelines/xai/fas1b/r6/`; chạy/import từ project root, không thêm thư mục version cũ vào sys.path. Tất cả import bên dưới dùng prefix `pipelines.xai.fas1b.r6.`.

## 1. File/module ownership và tương thích

| Owner | Source mới được đề xuất | Public API |
|---|---|---|
| dev1 | B/g2fix_contract/canonical.py | canon_bytes, sha1_bytes, sha1_text, sha1_obj |
| dev1 | B/g2fix_contract/provenance.py | text_leaves, sentence_spans, validate_provenance |
| dev1 | B/reporter_v6_g2fix/spec_loader.py | Spec |
| dev1 | B/reporter_v6_g2fix/pipeline.py | Config, CaseRunner, LoopDetected |
| dev1 | B/reporter_v6_g2fix/runrecord.py | RunRecorder (thin adapter) |
| dev1 | B/reporter_v6_g2fix/resources.py và các helper mới cùng package | load_v51_constants, helper tương đương bản ghim |
| dev2 | B/obs_g2fix/runrec.py | BlobStore, RunRecorder, read_record, verify_record, ReplayLLM, replay_case, ObservedLLM |
| dev2 | B/obs_g2fix/adapter.py | Adapter |
| dev2 | B/obs_g2fix/api_inner.py | make_inner, run_config, LiveCallBlocked |
| dev2 | B/evalharness_g2fix/pin_runtime.py | PinError, verify_pins, load_modules, run_isolated |
| dev2 | B/evalharness_g2fix/attribution.py | AttributionError, annotate_facts |
| dev2 | B/evalharness_g2fix/gate1_harness.py | facts, CLI facts/bytecheck/controls (offline) |
| dev2 | B/p4_g2fix/p4_run.py | Adapter alias, main CLI compatible |

Không sửa import paths/source cũ. Entry cũ tiếp tục là snapshot cũ, không redirect bằng symlink/chmod. Caller muốn fix phải opt-in version mới bằng qualified import hoặc `python -B -m pipelines.xai.fas1b.r6.p4_g2fix.p4_run ...`. CLI mới giữ `--arm --repeat --out --cases --fake --max-prompt-tokens --max-tokens --split --heldout --test-force-repeat`; release defaults từ effective spec, mọi safety gate cũ giữ nguyên, không thực thi live/heldout trong vòng sửa.

`CaseRunner(spec,res,Config(...),llm,recorder,seen_keys=None).run(case_id,board,pack)` vẫn trả `{"report":dict|None,"record":dict,"status":"ok"|"code_error","code_errors":[...]}`. `Config` giữ tên arm/max_rounds/max_tokens/run_salt/model/extra_body/seen_scope/force_repeat_retry; default hai tham số ngân sách = None (resolve từ spec), explicit giá trị khớp cũ vẫn được nhận. Thêm `test_override=False`, chỉ nhận True nếu spec.test_mode và llm.is_fake đều True; recorder/header phải ghi cờ này, release verifier từ chối chứng nhận.

`Spec(path,overlay_path=None,*,addenda=None,fix_docs=None,test_mode=False,expected_hashes=None)` giữ .data/.overlay/.sha1/.sem/rules()/prompt_lines()/param(); thêm .effective/.effective_sha1/.source_hashes/.decision_origins/.test_mode và `.resolve_config(config)->dict`. addenda=None tự resolve đúng addendum1–5 cạnh file draft5, không bỏ qua chúng. overlay nonempty không được lén thay khoá đã khoá. Release dùng pins đã công bố, không cho expected_hashes thay pins; chỉ test_mode=True cho phép fixture spec/addenda ở temp dir với expected_hashes={path:full_sha1} do test cung cấp trước load. Test-mode runner chỉ chạy llm.is_fake=True, header ghi test_mode, không đủ chứng nhận release. Nhờ vậy test conformance thay synthetic spec được mà không mở đường sửa spec khoá.

`resources.load_v51_constants()` mới giữ signature/giá trị ghim từ Reporter input 4e1a97cf, KHÔNG dùng reporter C c67e7e1f của evaluator để thay input v6. Dev1 không import cham/doc/nguon/evaluator.

## 2. Canonical/hash public contract (stdlib)

```python
from pipelines.xai.fas1b.r6.g2fix_contract.canonical import (
    canon_bytes, sha1_bytes, sha1_text, sha1_obj,
)
canon_bytes(value) -> bytes
sha1_bytes(value: bytes) -> str
sha1_text(value: str) -> str
sha1_obj(value) -> str
```

Semantics đúng §2 prereg, bad values → TypeError/ValueError, không coerce. Ví dụ `canon_bytes({"b":2,"a":"é"}) == b'{"a":"\xc3\xa9","b":2}'`; `sha1_obj(None)` là SHA-1(b"null"). Hash algorithm id `r6-g2fix-json-v1`. Không import implementation hash trong expected oracle test.

## 3. LLM/raw adapter

```python
from pipelines.xai.fas1b.r6.obs_g2fix.adapter import Adapter
Adapter(observed_or_replay, model, is_fake=False)
adapter.available: bool
adapter.is_fake: bool
adapter.complete_json(system: str, user: str, max_tokens: int) -> dict | None
adapter.last_meta: dict
```

ObservedLLM giữ constructor cũ `(inner,cache_dir,model,system_prefix="",extra_body=None,run_salt="",resume=False)` và `.call(system,user,max_tokens)`, `.reset_scope()`. Không đổi cache algorithm/K-3 baseline; baseline không dùng lớp mới này.

`inner`/`.call` result:

```python
{
 "text": str | None,                 # compatibility, không dùng thay raw_bytes
 "raw_bytes": bytes | None,          # ưu tiên nếu inner cung cấp
 "raw_origin": "sdk_text_utf8" | "provided_bytes" | "no_response",
 "prompt_tokens": int | None, "completion_tokens": int | None,
 "latency_s": float | None, "finish_reason": str | None,
 "model_returned": str | None, "http_attempts": int | None,
 "cache_key": str | None, "cached": bool | None,
 "transport_error": dict | None
}
```

Nếu chỉ text string, adapter mã hoá UTF-8 strict; nếu raw_bytes và text mâu thuẫn dùng bytes làm raw và báo mismatch (không âm thầm lấy text để parse). `last_meta` gồm raw_bytes/raw_origin/parsed/parse_status/parse_error/contract_status, toàn bộ metadata trên với tên token chuẩn `tokens_prompt,tokens_completion`; `adapter_cache_key` tách key Reporter guard. Metadata reset trước mỗi call, không rò call cũ khi exception.

Parse result có `parsed=dict|None`, `parse_status=ok|invalid_json|non_object|decode_error|no_response`, `parse_error={type,message}|None`; contract_status chưa validator kiểm là null, sau kiểm valid|invalid. Message lỗi phải không bí mật. Parsed JSON list/scalar → non_object, không gọi hợp đồng valid. Fence hoặc prefix/suffix vẫn raw byte nguyên nhưng parser rút dict theo thuật toán cũ. Lỗi transport/no response giữ metadata/exception trong stage, không làm mất attempted call. Không fabricate raw từ parsed; fake cũ chỉ hỗ trợ `raw_origin=synthetic_parsed`, không chứng nhận schema mới.

`api_inner.make_inner(allow_live=False,client_factory=None)` giữ signature/guard, chỉ test fake. Client factory fake có thể trả content string. Không thêm credentials vào record. Replay adapter phải dùng raw + metadata recorded qua cùng parser production.

## 4. JSONL schema mới, blobs và recorder

Header giữ khoá cũ và thêm:

```text
schema_version="r6-g2fix-record-v1"
hash_contract="r6-g2fix-json-v1"
source_hashes={path:full_sha1}
effective_spec_sha1=...
dependency_pins={...}          # references tới pin manifest/hash, không bí mật
seen_scope="case"
force_repeat_retry=false      # trừ fake test được khai
```

Events vẫn run_header/case_begin/stage/case_end/run_end. `run_end` thêm `events_sha1` (băm byte JSONL từ đầu tới trước run_end), `n_events_before_end,n_cases,n_stages,models_returned`. Writer dùng UTF-8 LF, verifier tính trên byte thực, không parse/serialize lại để kiểm seal.

Blob API:

```python
BlobStore(dir).put_bytes(data:bytes)->str
BlobStore(dir).get_bytes(sha1:str)->bytes
BlobStore(dir).put(text:str)->str        # alias UTF-8, tương thích
BlobStore(dir).get(sha1:str)->str         # decode strict
```

Hash tên đúng byte, reject sha không phải 40 hex và path escapes. Có file cùng tên phải kiểm byte hash; không overwrite. BlobStore reader không tạo folder/cache. Blob tồn tại nhưng content sai ném RecordError; không tồn tại ném MissingBlob.

Recorder mới giữ signatures cũ, mở rộng keyword-only:

```python
RunRecorder(run_dir,header)
.case_begin(case_id,pack_sha1,board_sha1,*,pack=None,board=None)
.stage(prompt=None,response=None,*,raw_bytes=None,parsed=None,draft=None,
       audit_states=None,**stage_fields) -> dict
.case_end(final,*,report=None,candidate_report=None)
.close(extra=None)
```

case_begin phải nhận pack/board để blob độc lập; `None` không được coi input hợp lệ với release schema. Thin Reporter RunRecorder(out_dir,header=None).write(case_record)/.close(lock=True,extra=None) giữ giao diện gọi cũ, nội bộ đưa dữ liệu raw/input/state cho dev2 recorder; không serialize parsed làm response. `header=None` chỉ fake test và đánh dấu, không đủ release verification.

case_begin thêm `pack_blob,board_blob`. Stage giữ toàn bộ khoá cũ, thêm:

```text
call_state = completed|no_response|blocked|not_called
attempt = null | {system,user,max_tokens,prompt_blob,prompt_sha1,
                  cache_key,adapter_cache_key,blocked_reason}
raw_origin; parse_status; parse_error; contract_status
parsed_blob; parsed_sha1; draft_blob
http_attempts; model_returned; transport_error
post_steps[] = {name,ordinal,units_changed,state_path,reason,before_kind,after_kind,
                before_blob,before_sha1,after_blob,after_sha1,status}
```

`attempt.prompt_blob` byte UTF-8 của `system+"\n"+user` (đúng prompt-string boundary production cũ), đồng thời system/user nguyên văn trong attempt được seal để phân biệt trường hợp join mơ hồ; max_tokens cũng phải khớp khi replay. system_prefix nếu được gửi riêng phải ghi header/attempt riêng, không mất. Completed/no_response: stage prompt_* = attempt prompt_*, max_tokens/key tương ứng; response_* là raw byte hash/blob hoặc null đúng outcome. `parsed_blob` là canonical dict hoặc canonical null nếu đã parse thất bại, `parsed_sha1` bằng tên blob. `draft_blob/draft_sha1` là state snapshot được stage dùng để validate/decide, không raw bytes.

Not_called/blocked: đủ các call field của addendum2 (cached,tokens_prompt,tokens_completion,latency_s,finish_reason,prompt_sha1,prompt_blob,response_sha1,response_blob,cache_key,max_tokens) đều null. Blocked vẫn có attempt riêng; `http_attempts=0`, model_returned=null; not_called http_attempts=null. Parsed fields null nếu không parse. Không giả blocked là response JSON null.

Audit trạng thái lưu canonical JSON; before_kind/after_kind là json|bytes. Parse raw→parsed dùng before_kind=bytes/before_blob raw và ghi state_path `raw`/reason chỉ rõ byte domain, after_kind=json/after_blob canonical parsed. Skipped step có status=skipped, reason, refs null; executed no-op status=executed, hai hash hợp lệ bằng nhau. before/after refs phải có trong blob verification.

case_end.final giữ keys cũ, thêm:

```text
delivery_status=ok|code_error
report_blob; candidate_report_blob|null
code_errors[]
draft_provenance=[{stage_seq,draft_blob,per_sentence_source:[...]}]
per_sentence_source=[...]
```

ok: report_blob canonical report; report_sha1 bằng blob. code_error: report_blob canonical null; report_sha1=sha1_obj(None), source=null, n_claims/n_template_claims vẫn dữ liệu đếm nếu biết (không được tính là giao); candidate nếu có riêng. Codeerror report=None không có delivered sentence; candidate/draft giữ lineage riêng để debug. Error list/status phải replay trùng, không chấp nhận chỉ hash null trùng.

## 5. Verify và production replay

```python
from pipelines.xai.fas1b.r6.obs_g2fix.runrec import (
    read_record, verify_record, ReplayLLM, replay_case, RecordError, MissingBlob,
)
read_record(run_dir) -> {header,cases,end,n_events}
verify_record(run_dir) -> {
  "status":"ĐẠT"|"CHƯA XÁC MINH"|"LỖI", "closed":bool,
  "n_cases":int,"n_stages":int,"problems":list,"missing_blobs":list
}
replay_case(run_dir,case_id,rebuild) -> {
 "case":str,"status":"TRÙNG"|"LỆCH"|"CHƯA XÁC MINH",
 "why":str|None, "verification":dict,
 "report_sha1_recorded":str|None,"report_sha1_replayed":str|None,
 "calls_used":int,"calls_recorded":int,"trace_equal":bool|None
}
```

Malformed input verifier trả LỖI có chẩn đoán, không exception làm caller vô tình bỏ gate; read_record có thể ném RecordError. replay_case preverify fail không gọi rebuild. Vô version/schema cũ → CHƯA XÁC MINH/unsupported_schema. Missing/unclosed → CHƯA XÁC MINH; corrupt/mismatch → LỆCH. Rebuild exception không dự kiến → LỆCH/rebuild_error (không bọc thành pass).

`rebuild(cid,replay_llm)` trả nguyên envelope CaseRunner.run; gọi CaseRunner mới với board/pack đọc từ verified blobs và recorder in-memory không ghi đè run gốc. API report-dict-only của replay cũ không đủ release; caller cũ vẫn dùng module cũ, không silent coercion ở module mới.

ReplayLLM có `.begin_case(cid)`, `.call(system,user,max_tokens,prompt_text=None)` tương thích và `.assert_consumed()`. Replay theo attempt order; blocked tái ném LoopDetected đúng lớp/semantics mà Adapter/CaseRunner mới bắt, no_response trả recorded outcome. Prompt text override vẫn phải khớp system/user recorded, không được dùng override để né so. Metadata latency/token/model/http_attempts copied từ record, clock replay mới không đưa vào trace.

Semantic trace = ordered `(stage,unit,call_state,attempt identity,raw/parsed/draft hashes,errors,fixed_keys,persist_keys,new_keys,decision,decision_reason,post_steps)` + final delivered status/report hash/source/per_claim_source/per_sentence_source/code_errors. Wall clock started/ended/seconds runtime mới loại khỏi so sánh, integrity record vẫn seal chúng. Không so trace tham chiếu rp_ref thay cho production replay_case.

## 6. Provenance API và schema

```python
from pipelines.xai.fas1b.r6.g2fix_contract.provenance import (
    text_leaves, sentence_spans, validate_provenance,
)
text_leaves(report) -> list[tuple[str,str]]   # (JSON pointer, string), deterministic
sentence_spans(text) -> list[tuple[int,int]] # spec regex, trim chỉ whitespace biên
validate_provenance(report,entries) -> list[dict] # [] iff complete/exact
```

JSON pointer RFC6901 escaping, list index zero-based; path sort deterministic, sentence ordinal zero-based. Nonempty strings (kể cả categorical) tạo ít nhất một span; whitespace-only tạo 0 span. Offsets Python Unicode codepoint, end-exclusive; không bytes offsets. Split prose đúng `(?<=[.!?])\s+(?=[A-Z])`; không đổi regex theo Gate1. Giữ mapping giao nhau khi Gate1 sentence_spans khác splitter này.

```python
{
 "case_id": str,
 "sentence_id": str,  # sha1_obj([case_id,field_path,ordinal,start,end,sentence_sha1])
 "field_path": "/observations/0/text", "ordinal":0,
 "start":0,"end":42,"sentence_sha1":sha1_text(exact_substring),
 "source":"llm"|"code"|"template",
 "role":"prose"|"metadata",
 "origin":{"part":"U1","stage_seq":1},
 "section":"converging_evidence", "index":0  # alias cũ, null nếu không áp dụng
}
```

Lineage theo nội dung thực, không tự gắn llm cho `/summary` nếu nó fallback. `/summary` alias integrated_rationale, `/uncertainty` alias uncertainty_note. Mọi string leaf khác (profile, next_steps, interventions.*, evidence.*, domain, error strings, metadata) cũng phải được bao phủ; nguồn metadata được code chép/gán là code. Không cần thêm text leaf vào report để lấy provenance. `sentence_id` case_id được truyền qua entries; validate kiểm unique/id/hash/coverage/overlap/gap không-whitespace và enum, không tự sửa.

## 7. Evaluator pins và binding

```python
from pipelines.xai.fas1b.r6.evalharness_g2fix.pin_runtime import (
    PinError, verify_pins, load_modules, run_isolated,
)
verify_pins(pin_manifest,*,bindings=None) -> dict  # raises PinError on mismatch
load_modules(reports,pack_sha="c67e7e1f",*,pin_manifest=None) -> (D,N)
run_isolated(request:dict,*,pin_manifest=None) -> dict
```

Manifest default mới: `B/evalharness_g2fix/dependency_pins_v1.json`, dev2 tạo **sau test prereg**, nộp trước scoring. Structure `{schema_version,local_files:{logical_name:{path,sha1}},external_distributions:{name:{version,origin}},bindings:{consumer:{symbol:provider}},python:{version,executable}}`. Dùng full hash, relative paths được resolve dưới root khai trước, worker attestation liệt kê mọi module thực nạp và binding/origin. Bootstrap phải từ chối dependency địa phương chưa kê, cả import động. `pack_sha=current` chỉ diagnostic nếu được khai; không đủ release E2 và không tự downgrade default.

Pins gốc đã đọc byte trực tiếp:

| Logical module | Đường dẫn từ project root | SHA-1 |
|---|---|---|
| cham_1b | pipelines/xai/fas1b/cham_1b.py | f9e9cd7d36b9a8133815d529405256d85f49c9a3 |
| doc_1b | pipelines/xai/fas1b/doc_1b.py | 0326be895879f6a6925f3f044c97e49bcd40bdef |
| nguon_1b | pipelines/xai/fas1b/nguon_1b.py | a902804cde2e3a8b3ef160655352fb7645e741bb |
| reporter C | pipelines/pipeline1c/agents/reporter.py | c67e7e1f67a04bfd704aa9e4bba372382f12d95f |
| specialist | pipelines/pipeline1b_choi_only/agents/specialist.py | be42c512231e87bf9937203d41d8c45949fa13eb |
| schemas | pipelines/pipeline1b_choi_only/agents/schemas.py | 9840ab94d8da68bdf13fa5c8bfbec06d824a725b |
| scripts._bench | pipelines/pipeline1b_choi_only/scripts/_bench.py | 026f272860212fa205a2c2e85dd48db4b53c0194 |
| eraser_1b | pipelines/xai/fas1b/eraser_1b.py | 30fff6a01bf13091b1260e7dc796e957f0f5f952 |
| ec_score | pipelines/xai/fas1b/gate3_ec/ec_score.py | 8a06f55080b1b0e539d0b118cd5bc90963a6fa67 |
| iw_cov | pipelines/xai/fas1b/gate3_iw/iw_cov.py | 39ae3f0e8e38807d236b3d0f96a79314b05dad25 |
| map_check | pipelines/xai/fas1b/gate3_iw/map_check.py | 582ff0e810de1f88870e2d1f1778b2613e7fb306 |

Đây là seed pins, **chưa đầy đủ closure** (mechanism, package __init__, dynamic imports, external libraries cần dev2 kê/ghim trước chạy). Không được coi bảng này chứng minh R4 đã đóng. `load_modules` mặc định chỉ nạp, không gọi N.build; clean trả đúng tuple để test legacy API. Contaminated các tên agents/scripts/doc/nguon/eraser/... không đạt phải ném PinError trước trả module. Không sửa interpreter của caller rồi giả là clean.

run_isolated(request) hỗ trợ `{"operation":"attest"}` không đọc dữ liệu; trả `{status:"ok",attestation:{files,bindings,external,manifest_sha1},result:...}`. Scoring operation theo gate harness và chỉ nhận dataset/report path được caller cấp; failure status=pin_error không có score. Subprocess environment không kế thừa PYTHONPATH/import pollution; các env khoa học hiệu lực allowlisted và ghi lại, không thay values để đạt số.

## 8. Fact attribution, E2 output

```python
from pipelines.xai.fas1b.r6.evalharness_g2fix.attribution import (
    AttributionError, annotate_facts,
)
annotate_facts(report, frozen_facts, extraction_trace, provenance,
               *, case_id, arm) -> list[dict]
```

Trace schema do **hợp đồng**, không phụ thuộc implementation:

```python
{
 "fact_index": int, "field_path": str,
 "fact_spans": [[start,end],...],    # offsets trong leaf report gốc
 "branch": "word"|"rank"|"unknown"|None,
 "occurrence_spans": [[start,end],...]  # cite item-dedup có thể nhiều occurrence
}
```

Mỗi frozen fact giữ đúng vị trí index/order từ `D.claims_of_report`. Dev2 tạo trace bằng instrumentation/shadow matcher chỉ thêm vị trí, không sửa doc_1b trên disk, không rerun sentence riêng để thay frozen labels. Frozen columns phải exact bằng nhau trước/sau annotation; test synthetic so đủ mọi column, không chỉ tổng số.

Rows thêm `fact_id=sha1_obj([case_id,fact_index,field_path,fact_spans])`, fact_spans, sentence_ids, sentence_sha1s, sentence_source (một enum nếu đúng một nguồn; mixed chỉ chẩn đoán), fact_source, attribution_status=exact|ambiguous|missing, branch, e2_eligible:bool. Không join chỉ bằng section/index/hash; dùng path+offset+hash và đúng occurrence.

Ambiguous/missing rows vẫn xuất trong diagnostics; entry tính E2 raises AttributionError, không bỏ rows. Rank override chỉ v6, fact_source=code khi kind=rank hoặc kind=direction & branch=rank; sentence_source vẫn nguồn thật. E2 eligible iff exact, delivered ok, sentence_source=llm, fact_source=llm và (`kind=link` hoặc `kind=direction & branch=word`). UK giữ label riêng theo prereg, không tự đổi thành NS hoặc drop khỏi tổng mô tả. Không tính metric mới từ cite/mixed.

`gate1_harness.facts(reports,record_dir=None,only=None)` mới giữ `(rows,src)` API; nếu record supplied phải verified đủ trước attribution. Không record chỉ diagnostic frozen facts, không được xuất E2 certified. CLI giữ facts/bytecheck/controls `--reports --record --out --pack-source`; E2 summary chỉ sau pin+record+attribution gates. `item_source` nếu giữ chỉ diagnostic, không dùng tính E2. Mọi Gate2/3 wrapper mới phải dùng pin_runtime; không tự chứng nhận P6 bằng test này.

## 9. Tiêu chuẩn test bàn giao

- Dev1 test imports obs_g2fix/evalharness_g2fix; dev2 test imports reporter_v6_g2fix/g2fix_contract. Cả hai được đọc tệp này trước mã, fixtures tổng hợp riêng, không đọc implementation mới bên kia.
- Test dirs mới `B/g2fix_tests_dev1/`, `B/g2fix_tests_dev2/`; không sửa tests/report/snapshot cũ. Chạy với `-B`, pytest `-p no:cacheprovider` nếu interpreter hiện có pytest; không cài gói nếu thiếu.
- Trước implementation: nộp test SHA-1, matrix IDs, expected fixture behavior và mutants; module chưa cài là pending, không tính pass. Sau code: tích hợp thật production recorder→blob→production replay, không rp_ref-only.
- Không có fallback API ngầm để test pass. Thay signature/schema phải có researcher addendum mới. Test độc lập → code → researcher MARK → reviewer; không dev nào tự nghiệm thu.

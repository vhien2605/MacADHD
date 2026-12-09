# R6-G2 FIX — INTERFACE addendum1: đóng các seam pha T

- Written_at: **2026-12-01T19:14:11+07:00**, lấy từ `date --iso-8601=seconds`.
- Finalized_at: **2026-12-01T19:18:36+07:00**, lấy từ `date --iso-8601=seconds`; docs gốc và 12 entry manifest test dev1 kiểm lại nguyên vẹn.
- Nguồn: hai tài liệu FIX gốc (`b5b337a2ab26224146774b357fa2c5c287561be4`, `2417f5b1fd2e0a1d6a916ab63b41529b5e08cea0`); README dev1 §116–143, support.py và các test pending/pins/adapter/attribution liên quan. Không đọc implementation mới hoặc bộ test dev2.
- **Chỉ đặc tả; chưa MARK/nghiệm thu.** API dưới đây DỰ KIẾN. Addendum này ưu tiên đối với đúng các seam được nêu; mọi phần không nêu giữ nguyên hai tài liệu gốc.
- Không sửa test đã nộp, docs gốc, mã, dữ liệu, flags, TASKS/log. Không API/held-out/install/spawn. Không đổi phương pháp, metric, E2 population, spec acceptance, F3/lexicon hoặc giới hạn đã khai.

Base B = `pipelines/xai/fas1b/r6/`; prefix P = `pipelines.xai.fas1b.r6.`. Tên rút gọn trong chữ ký dưới đây luôn nằm dưới P.

## 1. Verification scope, identity và header (pending 1–2)

### 1.1 Không nhầm schema pass với release pass

Mở rộng public API, defaults **fail-closed**:

```python
obs_g2fix.runrec.verify_record(
    run_dir, *, scope="release", trusted_identity=None
) -> dict
obs_g2fix.runrec.replay_case(
    run_dir, case_id, rebuild, *, scope="release", trusted_identity=None
) -> dict
```

`scope` chỉ nhận `"schema"|"release"`; giá trị khác → ValueError trước đọc. Kết quả verifier/replay luôn thêm:

```python
{
 "verification_scope": "schema" | "release",
 "identity_verified": bool,
 "release_certified": False,
 "execution_kind": "synthetic" | "live" | None,
 "test_mode": bool | None,
 # giữ nguyên status/problems/missing_blobs/... của interface gốc
}
```

`release_certified=False` là chủ ý: checksum/pin verifier KHÔNG cấp MARK/G2 hoặc quyền API/held-out. Header ghi `execution_kind` và `test_mode` bắt buộc; `fake=True` cũ có thể giữ alias nhưng không thay hai trường này. Lượt fake dùng **release spec/code** vẫn `execution_kind="synthetic",test_mode=False`; `test_mode=True` chỉ cho spec/pin/override tổng hợp.

- `scope="schema"` kiểm đủ JSONL/blob/trace/provenance/hash relations nhưng **không xác nhận identity khoa học**: identity_verified=False, release_certified=False. Có thể ĐẠT/TRÙNG **schema**; caller phải hiển thị scope, không gọi là release/E3 certified.
- `scope="release"` bắt buộc trusted identity từ caller, không tự tin hash nằm trong chính record. Thiếu trusted_identity → CHƯA XÁC MINH, reason `identity_required`, không rebuild. `test_mode=True` → CHƯA XÁC MINH, `test_mode_not_release`, dù mọi blob đúng.
- Header thiếu execution_kind/test_mode → LỖI cho schema version mới, không ngầm suy từ model/fake. Release identity sai/hỏng → LỖI, replay LỆCH. Thiếu identity/spec/dependency artifact bắt buộc → CHƯA XÁC MINH. Pre/postverify dùng cùng scope và trusted identity.
- Release-profile verification trên input tổng hợp được phép để test **kỹ thuật** identity/routing: execution_kind vẫn synthetic, test_mode=False; identity_verified=True nếu đủ pins, nhưng release_certified vẫn False, không phải kết quả ca thật hay giấy phép chạy.

**Tác động bộ test đã nộp:** support.header() hiện thiếu hai nhãn và dependency identity; không được nới default verifier để cho fixture đó pass. Giữ nguyên test/manifest đã nộp, ghi rõ expected cũ tại seam này đã được addendum làm chặt. Bổ sung fixture/test mới có nhãn và scope tường minh. Không tự tính skip hoặc test positive cũ là release coverage.

### 1.2 Trusted identity không tự cấp từ header

`trusted_identity` là dict **do coordinator/test caller cấp độc lập**, không đọc đường dẫn/hash tin cậy từ header:

```python
{"path": "/absolute/path/to/identity.json", "sha1": "<40 hex raw-file hash>"}
```

File JSON identity (dev2 lập inventory, dev1 đối chiếu Reporter/spec; coordinator chốt digest sau code) có đúng:

```python
{
 "schema_version": "r6-g2fix-identity-v1",
 "source_hashes": {"<project-relative source path>": "<full raw SHA-1>", ...},
 "spec": {
   "base": {"path": ".../reporter_spec_v6_draft5.json", "sha1": "..."},
   "addenda": [{"path": "...addendum1.json", "sha1": "..."}, ...], # đúng 1..5
   "fix_docs": [{"path": "coord/R6_G2_FIX_PREREG_CODEX_20261201.md", "sha1": "..."},
                {"path": "coord/R6_G2_FIX_INTERFACE_CODEX_20261201.md", "sha1": "..."},
                {"path": "coord/R6_G2_FIX_INTERFACE_ADDENDUM1_CODEX_20261201.md",
                 "sha1": "..."}],
   "effective_sha1": "<sha1_obj(Spec.effective)>"
 },
 "dependency_pins": {
   "path": "pipelines/xai/fas1b/r6/evalharness_g2fix/dependency_pins_v1.json",
   "sha1": "<raw SHA-1>"
 }
}
```

Các path trong file resolve dưới project root, không cwd/header; reject escape. trusted_identity.path bên ngoài root được phép để test fixture, nhưng các nguồn mà nó pin không được lấy từ header. Không checksum tự tham chiếu: source_hashes không gồm chính identity.json; digest identity do caller giữ ngoài file. Digest docs addendum này chỉ được điền sau khi tài liệu chốt. Không đòi pin manifest mới trước khi implementation tồn tại; đó là pending artifact, **không phải pending giao diện**.

Release verifier kiểm raw bytes file identity với digest caller, kiểm đầy đủ source_hashes thực tế và bằng map header (không cho thiếu closure), spec/addenda/docs với pins đã công bố, dependency manifest + closure/bindings theo runtime R4. Record giữ bản canonical identity trong blob `identity_blob`; blob phải bằng nội dung file trusted đã parse. Header thêm `identity_sha1` là raw file hash, không nhầm với hash canonical blob.

Fixture schema dùng `trusted_identity=None`, dependency_pins rỗng được phép **chỉ schema** với nhãn test_mode=True. Test release-profile dùng source/dependency artifacts thực của bản mới và pins test chốt độc lập trước run; không gọi test-owned support.py là source release, không dùng `{}` làm dependency certification. Không dùng build header để tự học pin mới rồi cập nhật expected sau thất bại.

### 1.3 Effective spec có nội dung kiểm được, không hash treo

`Spec.effective` chuẩn hoá thành JSON object với **đúng 4 khoá**:

```python
{
 "base": <toàn bộ parsed draft5 JSON>,
 "addenda": [<toàn bộ parsed JSON addendum1>, ..., <addendum5>],
 "config_defaults": {
   "max_rounds": 2, "max_tokens": 16000, "contract_repair_rounds": 1,
   "seen_scope": "case", "force_repeat_retry": False
 },
 "decisions": {
   "f3_strip": "reference_r6_f3",
   "f3_multicode": "all_cited_codes",
   "extra_stages": ["contract_repair_k"],
   "extra_decisions": ["loop_detected", "code_error"],
   "no_call_fields": "present_null",
   "evaluator_pack": "c67e7e1f67a04bfd704aa9e4bba372382f12d95f",
   "evaluator_specialist": "be42c512231e87bf9937203d41d8c45949fa13eb",
   "loop_scope": "case",
   "code_error_delivery": "none",
   "force_repeat_retry": "declared_fake_only",
   "record_schema": "r6-g2fix-record-v1",
   "hash_contract": "r6-g2fix-json-v1"
 }
}
```

Số config_defaults phải **đọc/đối chiếu từ nguồn** như tài liệu gốc, không hard-code số trên để giả loader đọc spec. Synthetic test thay các nguồn tương ứng nhất quán phải làm defaults thay đổi. Các decisions là diễn giải hữu hạn addenda đã khai, không generic merge văn xuôi. `.decision_origins` nằm ngoài effective payload để không phụ thuộc absolute path; map mỗi decision/default tới project-relative source path + JSON key hoặc mục tài liệu này. `.source_hashes` bao gồm base/addenda/fix docs, không gồm effective payload/self.

Header thêm `effective_spec_blob` (canonical bytes của effective), `effective_spec_sha1` bằng blob name. Release verifier phải tái resolve nguồn từ trusted identity bằng cùng `Spec` và đối chiếu payload/hash/config, không chỉ so hai chuỗi hash do record tự khai. Để không circular: spec_loader chỉ import stdlib/contract thuần, **không import pipeline, recorder hoặc obs**; verifier lazy-import qualified spec_loader là đủ, không thêm framework resolver mới.

Header `dependency_pins` có đúng `{"manifest_path": <project-relative>,
"manifest_sha1": <raw SHA-1>, "manifest_blob": <canonical JSON blob hash>}`. Release kiểm path/hash/nội dung bằng trusted identity, rồi verify_pins; manifest thiếu bindings/closure/external inventory không ĐẠT. Schema-only fixture có thể `{}` và phải test_mode=True.

Seam dựng header mới:

```python
obs_g2fix.runrec.build_run_header(
    fields: dict, *, trusted_identity: dict | None,
    execution_kind: str, test_mode: bool
) -> dict
```

Hàm giữ các trường cấu hình gốc, resolve/điền source/effective/dependency identity như trên, không ghi file hay tạo flag, không tự tính lại expected source pins từ mã vừa sửa. Không có trusted identity chỉ tạo header schema-only với test_mode=True; nếu yêu cầu test_mode=False thì ném RecordError. Blob payloads đưa vào recorder qua `header_payloads`:

```python
RunRecorder(run_dir, header, *, header_payloads=None)
# header_payloads = {"identity": parsed_identity | None,
#                    "effective_spec": effective | None,
#                    "dependency_manifest": parsed_manifest | None}
```

build_run_header trả header JSON thuần; caller đọc payload từ **các nguồn đã verify** để truyền header_payloads. Writer đối chiếu payload với refs có sẵn, không sửa expected để làm khớp. Thin Reporter RunRecorder cũng nhận keyword header_payloads và chuyển nguyên sang writer. Thiếu payload nhưng blob đã có và đúng được chấp nhận; release không được thiếu cả payload lẫn blob.

## 2. Release-profile CaseRunner integration fixture (pending 1)

Không cần fixture ca thật. Dev1 và dev2 dùng cấu trúc tổng hợp giống nhau, mỗi bên tự dựng expected/LLM oracle; fixture vào test bổ sung, không source production. Mẫu tối thiểu:

```python
case_id = "synthetic_g2_01"
board = {
 "final_risk_level": "high_risk", "overall_confidence": 0.8,
 "agreement_level": "high",
 "integrated_rationale": "The pattern needs clinical review [E1].",
 "uncertainty_note": "Further assessment is needed.",
 "recommendation": "Seek clinical review.",
 "intervention_suggestions": [{
   "focus_area": "Follow-up", "reason": "Review the signs [E1].",
   "suggested_action": "Arrange further assessment.", "priority": "medium"
 }]
}
pack = [
 {"id":"E1","domain":"Behavioral","feature":"synthetic_signal_a",
  "meaning":"A synthetic task measure","finding":"higher than control children",
  "child":"2","typical":"1",
  "comparison":"higher than 8 of 10 control children",
  "link":"Matches the ADHD group pattern","points_to":"higher_risk",
  "strength":"rõ","reliability":"normal","added":False},
 {"id":"E2","domain":"Behavioral","feature":"synthetic_signal_b",
  "meaning":"A second synthetic task measure","finding":"higher than control children",
  "child":"4","typical":"3",
  "comparison":"higher than 7 of 10 control children",
  "link":"Matches the ADHD group pattern","points_to":"higher_risk",
  "strength":"rõ","reliability":"normal","added":False}
]
```

Đây là dict input CaseRunner, không bắt dev thêm synthetic feature vào DIRECTION/lexicon. FINDING được cấp tường minh; cặp FINDING mặc định higher/lower của feature lạ theo luật hiện hành, không dùng fixture để đổi luật. Để test S3 thay riêng unit, bổ sung E3 cùng dạng nhưng domain Oculomotor, finding="lower than control children", comparison="lower than 2 of 10 control children", points_to=lower_risk, số 1 vs 2, sao cho unit khác; test tính unit từ spec chứ không hard-code U index theo implementation. Mỗi câu oracle ghi FINDING/codes/slots đúng prompt của unit; các trường tự do không bịa số. Không đòi sửa bộ fixture lịch sử.

Chạy release spec+resources pinned, `Config(arm=...,model="fake",run_salt="...")`, Adapter fake raw thật, writer production, replay CaseRunner production từ pack/board blob và ReplayLLM. Header fake/synthetic, test_mode=False, trusted source identity thực. Test cùng runner qua ≥2 case tổng hợp để kiểm reset scope. Code_error fixture dùng fake inner ném qualified LoopDetected ở raw/contract-repair theo addendum5 (record giữ blocked attempt thật); hook force_repeat_retry chỉ kiểm dừng retry/fallback, **không tự nó chứng minh code_error**. Không thêm hook vận hành mới và không tạo một output lỗi rồi giả đó là code_error thật. Từng injection phải ghi fake/test context; source invariants không được sửa để hard-code case.

Bổ sung routing clean/retry/claim fallback/full fallback S1a/S1/S2/unavailable/repair success+failure/code_error; chỉ test đã thực thi mới tính coverage. Pending 1 được đóng **giao diện**, integration production vẫn pending tới khi source/identity mới có.

## 3. Exception qualified và attempted-call replay (pending 3)

Một định nghĩa duy nhất tại:

```python
from pipelines.xai.fas1b.r6.g2fix_contract.errors import (
    LoopDetected, TransportFailure, LiveCallBlocked,
)
LoopDetected(cache_key, *, adapter_cache_key=None,
             blocked_reason="duplicate_key", attempt=None)
TransportFailure(message, *, meta=None)
```

Ba lớp kế thừa RuntimeError; LoopDetected giữ các thuộc tính theo keyword; TransportFailure.meta là dict outcome không bí mật. `pipeline.LoopDetected`, `runrec.LoopDetected`, `api_inner.LiveCallBlocked` là **alias cùng object**, không subclass khác. Contract errors chỉ stdlib, không import obs/Reporter. PinError vẫn ở pin_runtime, AttributionError vẫn ở attribution, không cần gom toàn bộ exception.

api_inner chỉ chuyển terminal transport failure đã nhận diện (sau ngân sách retry cũ) thành TransportFailure với http_attempts/latency đã biết. Không tăng số retry hoặc đổi guard. LiveCallBlocked và lỗi lập trình không được bọc thành TransportFailure để fallback che lỗi. Replay không thử HTTP lại, chỉ phát outcome/meta đã ghi.

`attempt` thêm `index` int zero-based, tăng cho **mọi attempted call trong ca**, kể cả blocked/no-response; reset đầu ca. Nó không phải global stage seq. Prompt/max_tokens/key giữ đúng interface gốc.

| Outcome | Stage call fields | attempt/outcome, replay |
|---|---|---|
| completed | metadata recorded; prompt/response raw refs thật; cached bool hoặc null nếu nguồn không biết | ReplayLLM.call trả raw_bytes và metadata gốc, dùng 1 attempt |
| no_response do transport | prompt refs/max_tokens/key thật; response refs null; cached/token/model/finish unknown=null; http_attempts từ meta nếu biết | raw_bytes=None/raw_origin=no_response; parse_status=no_response, parse_error và transport_error có type/message; parsed blob canonical null; call dùng 1 attempt |
| blocked trước HTTP | call fields addendum2 null; http_attempts=0, response/parsed refs null; decision=loop_detected | attempt chứa prompt/key/index/blocked_reason; replay ném qualified LoopDetected, dùng 1 attempt |
| not_called | call fields null; http_attempts=null, attempt=null | không consume |

Adapter reset metadata trước call. Gặp TransportFailure: giữ meta được cấp, normalize no_response, `.complete_json` trả None để routing hợp đồng/fallback hiện hành xử lý, không giả raw JSON null. Gặp LoopDetected/LiveCallBlocked: **re-raise**, không đổi thành parse fail/template. Unknown exception: reset metadata, re-raise; không âm thầm coi là expected transport. Metadata no_response phải có parse_error `{type:"no_response",message:...}`; transport_error giữ type/message gốc.

Blocked/not_called không parse: parse_status/parse_error/contract_status=null và parsed_blob/parsed_sha1=null. Blocked raw_origin=no_response nhưng khác transport ở call_state/attempt; not_called raw_origin=null. TransportFailure.meta chỉ điền thông tin thực đã biết (tokens/cached/http_attempts/latency...), thiếu key → null; không tự gán attempts=1 cho exception chưa biết đã gửi HTTP chưa. Test cho explicit http_attempts=2 phải giữ 2.

Public seam cho trường hợp Reporter guard chặn **trước** Adapter.call:

```python
Adapter.record_blocked(attempt: dict) -> None
ReplayLLM.record_blocked(attempt: dict) -> None
```

CaseRunner gọi Adapter.record_blocked khi ghi blocked stage; Adapter chuyển tới inner nếu có method cùng tên, còn live/fake inner thường không có thì chỉ cập nhật last_meta blocked, không gọi HTTP. ReplayLLM kiểm exact attempt/index/prompt/max_tokens/keys, consume đúng blocked entry. Nếu ReplayLLM.call đã consume entry này và ném LoopDetected thì record_blocked với cùng index/content chỉ acknowledge, không consume lần hai; index/content khác ném RecordError. Không tìm kiếm/bỏ qua tới entry “giống prompt”. `.assert_consumed()` kiểm cả blocked và transport entries. ReplayLLM.call khi next entry blocked ném LoopDetected(attempt=recorded_attempt); không bịa response.

Đồng nhất key/latency metadata được ghi, không tự chạy guard mới rồi quên consume blocked record. Loop scope/guard fake-only giữ nguyên addendum4/5, không dùng seam để tắt guard ở release.

## 4. Worker attestation và parent rejection (pending 4)

Mở rộng đúng một seam, không cần RPC/framework mới:

```python
pin_runtime.run_isolated(request, *, pin_manifest=None, transport=None) -> dict
# transport(request: dict, *, pin_manifest: str) -> dict
```

`transport=None` dùng subprocess production. Test inject callable trả worker envelope; parent **vẫn chạy cùng validator** như subprocess thật, không có đường skip attestation. Seam này chỉ thay transport của evaluator offline, không được expose CLI flag tắt pins. Test canary score phải không ra ngoài nếu attestation sai.

Worker envelope thành công:

```python
{
 "status":"ok",
 "attestation":{
   "manifest_sha1":"<raw hash>",
   "files":{"<logical name>":{"path":"<project-relative>","sha1":"..."}},
   "bindings":{"<consumer>":{"<symbol>":"<provider module>:<symbol>"}},
   "external":{...}, # cùng map external_distributions trong manifest
 },
 "result": ...  # attest operation: null; scoring: kết quả operation
}
```

files phải bao phủ **đúng local_files manifest**; bindings đúng toàn map manifest; external đúng manifest, không chỉ có vài seed. Provider inventory kiểm đúng origin+hash và object binding ở worker trước/sau operation; parent không thể tự chứng minh object identity worker từ text, nhưng phải reject claim thiếu/sai trước trả result. `manifest_sha1` không đủ thay cho full maps. Parent tự verify_pins của manifest được cấp trước gọi transport và đối chiếu response, không cho worker tự chọn manifest. Missing/unexpected/error status hoặc map khác → trả:

```python
{"status":"pin_error","reason":"attestation_mismatch","problems":[...]}
```

Không có result/score/scores hoặc attestation thành công giả trong response lỗi. Transport exception/malformed response → pin_error, reason transport_error/malformed_response tương ứng. Worker thực trả pin_error cũng được giữ dưới dạng lỗi không result. Không công bố score rồi mới kiểm attestation. `operation=attest` không đọc report/dataset hoặc N.build; test injection không được gọi scoring thật.

## 5. Ambiguous diagnostics và trace seam (pending 5)

Giữ signature annotate_facts; exact toàn bộ trả rows. Bất kỳ invalid/missing/ambiguous attribution → ném `AttributionError` **sau khi đã lập diagnostics cho toàn bảng**, không mất fact và không tự loại khỏi mẫu số:

```python
AttributionError(message, *, rows, problems)
error.rows: list[dict]        # len/order bằng frozen_facts, kể cả row lỗi
error.problems: list[dict]    # [{fact_index,reason,candidates:[...]}]
error.diagnostics == {"rows": error.rows, "problems": error.problems}
```

Mỗi candidate gồm field_path, start,end,sentence_id,source; không bịa candidate nếu path/span không có (list rỗng). Row unresolved giữ frozen columns nguyên, `attribution_status="missing"|"ambiguous"`, candidates list, sentence_ids của các candidate hợp lệ theo thứ tự offset, sentence_source="mixed" nếu nhiều nguồn (null nếu không có), fact_source=null, e2_eligible=False. E2 entry bắt exception để xuất diagnostics artifact rồi **dừng tính E2**, không dùng False để loại rows và tiếp tục chấm. Invalid provenance/trace là error có reason, không sửa input. Empty fact list hợp lệ trả [] nếu provenance hợp lệ; thiếu toàn bộ trace cho fact không được coi empty success.

Trace production có public seam:

```python
evalharness_g2fix.attribution.extract_facts_with_trace(
    report, C, seq, *, D
) -> (frozen_facts, extraction_trace)
```

D là module doc_1b đã pin; dùng nguyên item/context và output frozen, instrumentation/shadow chỉ thêm offsets. Không require N.build/dataset để test synthetic C/seq. Trả đúng trace schema gốc và một trace entry cho mỗi frozen fact, cite dedup giữ mọi occurrence. Wrapper phải kiểm frozen columns trùng kết quả D.claims_of_report nguyên report; không monkeypatch D vĩnh viễn. Synthetic golden bổ sung pair/range/rank/phase/link/direction word/rank/unknown và repeated cite; không mở rộng Gate1 sang trường tự do.

## 6. P4 fake-only injection, guard order, exits (pending 6)

```python
p4_g2fix.p4_run.main(argv=None, *, hooks=None) -> int
```

Module `__main__` dùng SystemExit(main()); argparse help vẫn SystemExit(0), syntax error được main chuyển thành int 2. Hooks là dict có đúng:

```python
{
 "is_fake": True,
 "gate_exists": callable, # gate_exists(name) -> bool, name="g2"|"heldout"
 "load_split": callable,  # () -> {"dev":[synthetic ids], "heldout":[synthetic ids]}
 "load_cases": callable,  # (ids:list[str]) -> {id:{"board":dict,"pack":list}}
 "run_cases": callable,   # (args, cases:dict) -> int
}
```

Hooks chỉ được nhận khi argv có --fake, hooks.is_fake is True, và đủ/đúng callable keys. Sai → exit int 4 trước gọi hook/input/client. `run_cases` chỉ seam orchestration để guard test chứng minh có/không tiến tới execution; **không tính CaseRunner coverage**, routing/replay integration phải dùng API production §2. Không có hooks thì dùng production split/case reader/runner. Không tạo bất kỳ flag nào.

Thứ tự bắt buộc:

1. Parse args và kiểm arm/repeat/out cú pháp; repeat âm → 2. Kiểm hooks/fake và `--test-force-repeat` khi không --fake → 4.
2. `--fake` cùng `--split heldout` **hoặc** `--heldout` → 4 vô điều kiện, trước cả gate/split/case read. Vì fake không phải đường mở held-out.
3. Non-fake: thiếu cổng g2 → 4 trước split/case read/client; heldout chỉ khi đủ --split heldout + --heldout + cả g2/heldout gates, nếu không → 4. Chỉ đọc boolean flags có thật, không đọc dữ liệu. Test vòng này **không chạy nhánh live/heldout**, không inject hooks để giả live được phép.
4. Chỉ sau guards đọc split (metadata), reject case ngoài split → 2 trước load_cases; chỉ gọi load_cases với ids đã chọn. Test dùng split/case hooks tổng hợp, không đọc split/dữ liệu thật.
5. Input/identity/blob integrity error hoặc output đã tồn tại → 3; success fake execution → 0. Không swallow pin/integrity exception thành status success; không overwrite output.

Fake không cần G2 flag nhưng vẫn không được chạy heldout, không cho phép test override rò vào live. Test gate_exists spy và reader/client spy phải chứng minh rejection sớm, không chỉ nhìn exit code. Các nhánh method/scientific permission vẫn như chương trình gốc; đây là guard kỹ thuật.

## 7. audit_states container và raw mismatch

Chốt `.stage(..., audit_states=...)` là mapping theo **local post_step.ordinal**:

```python
audit_states = {
  0: {"before": <bytes nếu before_kind=bytes, JSON value nếu json>,
      "after":  <bytes nếu after_kind=bytes, JSON value nếu json>},
  1: {"before": ..., "after": ...},
}
```

None nghĩa refs post_steps đã có trong store (cách test đã nộp dùng vẫn hợp lệ). Ordinal unique trong stage, key mapping int đúng ordinal, không âm; reject key dư/thiếu bên hoặc states cho skipped step. JSON null là **giá trị snapshot hợp lệ**, không phải absent; phân biệt bằng membership `"before" in entry`. Bytes phải bytes, không encode JSON tự động. Writer ghi state blob rồi so **mọi expected refs/hash không-null đã cấp**, mismatch ném RecordError, không ghi đè hash expected để “sửa” fixture. Refs thiếu thì writer điền tính được; refs đã có nhưng state không cấp phải đọc/verify blob. Skipped step refs null, không cần entry audit_states. Validate đủ trước emit stage (không để một stage nửa-valid đi vào JSONL).

Adapter.last_meta có key bắt buộc:

```python
"raw_text_mismatch": None | {
  "type":"raw_text_mismatch",
  "raw_sha1":"<SHA-1 raw_bytes>",
  "text_sha1":"<SHA-1 UTF-8 text>"
}
```

Chỉ so nếu cả raw_bytes và text string có mặt; equal → None, khác → diagnostic dict, parse/raw vẫn dùng bytes. Khi một bên vắng → None. Reset key mỗi call, chuyển key sang stage, replay giữ nguyên. Không thêm content/token bí mật vào diagnostic. Không coi diagnostic là F3/factuality error mới.

## 8. Ma trận bổ sung và giao việc để mở pha I

Không sửa/ghi đè test source/manifest đã nộp. Mỗi dev thêm module `test_addendum1_*.py` + fixture/helper mới và manifest bổ sung có giờ; giữ lịch sử pending/assertion superseded rõ ràng.

| ID bổ sung | Dev1: test độc lập dev2 | Dev2: test độc lập dev1 |
|---|---|---|
| A1-ID | schema scope có nhãn nhưng identity_verified=False; default release thiếu trusted/unlabelled/test_mode fail-closed; trusted identity/effective/dependency missing, tamper, drift, bỏ closure | Spec.effective exact shape/default đọc nguồn; conflict/reordered/missing addenda; test_mode synthetic không thành release; thin recorder chuyển header_payloads |
| A1-INT | production writer/Adapter/ReplayLLM + actual CaseRunner routing/calls §2, multicase, report/status/errors exact, source/code drift | Reporter với raw fake thật và shared exception; clean/retry/S3/S1a/S1/S2/unavailable/repair/codeerror; không dùng envelope giả thay actual routing |
| A1-LOOP | direct ReplayLLM blocked consume, Reporter-guard record_blocked, acknowledge không consume đôi, index/content sai reject; no_response giữ meta/null/raw absence | alias exception object identity, guard không gọi HTTP; record_blocked chuyển đúng attempt/reset; transport vs unexpected exception vs LiveCallBlocked |
| A1-ATT | inject thiếu/sai files/bindings/external/hash, canary result/score bị reject; transport lỗi; worker attest không dataset | Không cần đọc implementation dev2; test Reporter không import pin/evaluator để tránh circular |
| A1-ATTR | exception.rows/problems/candidates đủ mọi fact; missing/ambiguous không drop; shadow trace golden đủ loại, labels/order exact | complete provenance mọi leaf và origin khi fallback/restore; không tự gán llm theo field |
| A1-GUARD | main fake hook deny heldout/repeat invalid trước mọi reader/client; split allowlist/outside split; default no flags; không chạy live/heldout | Reporter hook/config test_override chỉ declared fake; release guard không bị alias exception/fake seam vô hiệu |
| A1-AUDIT | audit_states positive JSON/bytes/null/no-op/prestored refs; mismatched expected, dư/skipped/key lỗi fail; raw_text_mismatch exact/reset/copied | Reporter adapter chuyển audit_states đúng ordinal/domain và giữ mismatch metadata, không serialize parsed thành raw |

**Coordinator:** gửi addendum này cho cả hai dev, yêu cầu nộp test bổ sung/hash và mapping đóng 6 pending + 2 seam. Chốt phần test bổ sung trước khi bắt đầu implementation; source/pin manifest chưa tồn tại tiếp tục pending thực thi, không chờ thêm quyết định giao diện.

**Implementation sau chốt test:** dev1 làm Reporter/Spec/thin recorder/provenance và contract/errors thuần; dev2 làm obs/raw/replay/header identity verifier, pin worker/attestation, attribution trace và P4 hooks. Không ai tự nghiệm thu. Test chéo → researcher MARK trên manifest mới → reviewer độc lập; G2/API/held-out vẫn đóng. Nếu buộc đổi khoa học/metric/F3/acceptance thì NEEDS_USER, không dùng addendum kỹ thuật này để tự quyết.

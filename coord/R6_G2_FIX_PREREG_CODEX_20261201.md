# R6-G2 FIX — khai trước kỹ thuật (Codex researcher mới)

- Written_at: **2026-12-01T18:57:28+07:00**, lấy trực tiếp `date --iso-8601=seconds`.
- Finalized_at: **2026-12-01T19:02:31+07:00**, lấy trực tiếp `date --iso-8601=seconds`, sau kiểm hash nguồn và rà giao diện.
- Trạng thái: **SPEC/INTERFACE READY; CHƯA implementation, CHƯA MARK, G2 vẫn BLOCK**. Đây là addendum kỹ thuật sau review, không phải kết quả kiểm thử hoặc giấy phép chạy.
- Giao diện bắt buộc: `coord/R6_G2_FIX_INTERFACE_CODEX_20261201.md` (cùng mốc soạn). Hai tệp phải được chuyển nguyên vẹn cho cả hai dev trước khi viết test.
- Phạm vi nguồn: đã đọc theo thứ tự HANDOFF_CODEX → PROGRAM_R6 → TASKS/HANDOFF; P2 spec/prereg draft5; toàn bộ JSON addendum1–5; MD `reports/R6_P3_F3_addendum2_researcher_20261201.md`; hai INTERFACE Reporter/obs; đọc có mục tiêu các giao diện production. Không có graph hiện hữu; không xây graph, không API, không đọc từng ca held-out.

## 1. Thẩm quyền và bất biến

Nguồn khoa học vẫn là `reports/R6_P2_khai_truoc_draft5_researcher_20261201.md` (f5f7c290) và spec draft5 + addendum1–5 dưới `pipelines/xai/fas1b/r6/spec/`. Thứ tự áp dụng: draft5 → addendum1 → 2 → 3 → 4 → 5 → **chỉ các sửa kỹ thuật được chỉ đích danh ở đây**. Không generic merge văn xuôi thành quy tắc mới. Mâu thuẫn không được giải quyết rõ ở hai tệp này phải báo researcher/coordinator trước mã.

Không đổi Specialist, Board, gói đầu vào, dataset/nhãn, split, seed, model, arm, k, metric, mẫu số, acceptance AC1–AC8, E2/E2b/E-CONF, quy tắc Holm, baseline K-2/K-3, F3/lexicon hay bộ câu niêm phong. Giữ các giới hạn F3 52,1%/12,6% đã công khai; số này không được coi là test lại của nhóm mới. Không thêm nhãn người/LLM-judge, API, gói, nhánh nghiên cứu hoặc điều chỉnh theo ca. Test mới chỉ dùng fixture tổng hợp offline; không chạy corpus thật/held-out trong vòng sửa này.

Reviewer là yêu cầu phải đóng, KHÔNG mặc định mọi gợi ý của reviewer là giải pháp. Lựa chọn kỹ thuật dưới đây đóng đúng phản ví dụ R1–R5 và mục 4, không thay cách chấm. Chưa khẳng định metric cũ đã đổi hoặc đã tái lập.

### Nguồn đã đối chiếu SHA-1 đầy đủ

| Nguồn | SHA-1 |
|---|---|
| G2 review `reports/R6_G2_review_reviewer_20261201.md` | `5b1f7a6b2b1ce34113aa1491484645ad9fedb088` |
| Manifest Reporter cũ | `811d85afe4917372cb0890d8e3b4be79ac5fec6e` |
| Manifest dev2 cũ | `ee758ac1c9c96d6569e1bfe64aff9485eff73e23` |
| Spec draft5 | `67fb02e450ed93386b170f13b2ad4a1fadb31f23` |
| Addendum1 | `6a4f776e4d1983aed79066889ca216f46b056f14` |
| Addendum2 | `6fb27fe6d2b4d808d5b7dc1802d1da47c44b004f` |
| Addendum3 | `7de9ed8c7d06b51828197072b55d15318f5537be` |
| Addendum4 | `88229a9b1b941cc58fd7bc4fe1b8cec4b61c3359` |
| Addendum5 | `3555da6578ff596105e7fdef9958c43efaa4ea97` |

Manifest cũ có base `pipelines/xai/fas1b/r6/`. Không sửa/chmod lại các snapshot, manifest, test cũ, baseline hoặc dữ liệu. Source mới song song: `reporter_v6_g2fix/`, `obs_g2fix/`, `evalharness_g2fix/`, `p4_g2fix/`, `g2fix_contract/` dưới base R6. Đây là phiên bản mã cho chương trình hiện tại, không phải nhánh nghiên cứu/git branch. Tên mô-đun qualified mới tránh import nhầm mô-đun ngắn cũ.

## 2. R1 — Một chuẩn hash, tách object và byte

Chọn hợp đồng `r6-g2fix-json-v1`: `json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")`, SHA-1 hex 40 ký tự. Chỉ JSON-native values, key string; không `default=str`, không NaN/Infinity, không tự làm tròn/chuyển số hay Unicode normalization. Thứ tự object key không quan trọng; thứ tự list, giá trị và mọi ký tự string là quan trọng. `1` và `1.0` giữ serialization của Python, không tuyên bố RFC8785. `sha1_obj(None)` là hash byte `null`.

Raw/prompt/text SHA-1 tính trên byte gốc (`str` → UTF-8 strict một lần), không qua JSON/strip/newline conversion. Tên blob là hash byte nội dung thực. Report, board, pack, parsed, draft và before/after dùng chuẩn object chung; sentence_sha1 dùng byte của đúng substring cuối. Định nghĩa chỉ ở `g2fix_contract.canonical`, cả dev dùng; test oracle hash phải tự tính bằng stdlib, không gọi helper đang kiểm. Không đổi cache-key algorithm trong sửa này; ghi riêng key của các lớp nếu hai lớp có key khác, không ghi đè key adapter.

Header ghi hash-contract id, hash nguồn và effective-spec. Record cũ đọc để chẩn đoán bằng entrypoint cũ; không viết lại hash cũ, không âm thầm coi record không có version là schema mới.

## 3. R2 — Xác minh production fail-closed trước TRÙNG

Schema mới `r6-g2fix-record-v1`, vẫn **một `run.jsonl`**. Footer chốt số event/stage/case và SHA-1 chuỗi byte JSONL trước footer. Đây là integrity checksum cho phát hiện hỏng, không phải chữ ký/chống kẻ sửa đồng thời checksum.

Production replay phải gọi verifier toàn run trước callback dựng lại; kiểm lại ngay trước trả TRÙNG để bắt thay đổi trong lúc replay. Đọc blob theo binary, xác minh SHA-1, loại path traversal/symlink ra ngoài store; không chỉ thử response của lời gọi đã tiêu thụ. Kiểm mọi tham chiếu: prompt, raw response, parsed, draft, board, pack, delivered report (kể cả JSON null), candidate nếu có, mỗi before/after audit. Không đọc cache, không gọi mạng, không thay bằng parsed khi raw thiếu. Metadata embedded cũng nằm trong seal record.

Kiểm đủ header/footer, version/hashes, thứ tự begin→stage→end, case id duy nhất, seq tăng, không stage lạc ca/duplicate end, count footer, trường bắt buộc, quan hệ hash/blob, raw/parse-status, delivered status và provenance. Blob bắt buộc bị bỏ cả reference không được lách verifier. Run chưa close/thiếu blob/schema legacy không hỗ trợ → **CHƯA XÁC MINH**; JSONL hỏng, hash sai, cấu trúc/semantic contract sai → verifier **LỖI**, replay **LỆCH** kèm reason. Thiếu cùng hỏng: LỖI ưu tiên. Không trường hợp nào ở trên được TRÙNG.

TRÙNG yêu cầu verifier ĐẠT ở hai đầu, code/spec pins khớp, replay dùng đủ và đúng thứ tự mọi attempted call (cả loop bị chặn/transport failure), prompt bytes + max_tokens khớp, report trùng canonical và semantic trace trùng. E3 vẫn chính xác từng trường báo cáo, không dung sai. Trace không so clock runtime mới; so decision/errors/draft/audit/provenance/delivery và metadata được phát lại nguyên từ record.

E3 áp cả code_error: delivery_status=code_error, report=None, report_sha1=sha1_obj(None), source=null (không giả template), n_code_error riêng theo addendum5. Candidate sinh trước lỗi L3 nếu có lưu riêng, không giả là delivered report. Callback phải trả result envelope đầy đủ để so lỗi/status, không thể chỉ trả None rồi coi mọi code_error giống nhau.

## 4. R3 + mục 4.1–4.3 — Raw, parse, metadata, post audit, conformance

### Raw boundary

Byte nguyên gốc là byte **message content được adapter nhận**; nếu SDK chỉ cung cấp Unicode string thì lưu đúng UTF-8 của string đó, ghi `raw_origin=sdk_text_utf8`. Không tuyên bố lưu HTTP/TLS wire bytes mà SDK không cung cấp. Fake có thể cấp bytes để test CRLF, Unicode, fence, prefix/suffix, NUL, invalid UTF-8. Không trim/normalize/serialize parsed làm raw.

Lưu raw riêng với parsed object + parse outcome (`ok|invalid_json|non_object|decode_error|no_response`); schema contract failure là trường riêng, không đồng nhất parse fail. Giữ thuật toán rút object của adapter hiện tại (JSON toàn chuỗi rồi object cân bằng ngoặc đầu tiên parse được); bổ sung chẩn đoán không thay nhiệm vụ parse. Không JSON/UTF-8 → parsed=None nhưng raw blob còn nguyên; raw rỗng byte cũng khác không có response. Chỉ transport/blocked không nhận content mới raw=null, có reason. Dict-only fake cũ không có raw chỉ dùng compatibility test, phải gắn `raw_origin=synthetic_parsed`; không đủ điều kiện chứng nhận raw/replay mới.

Ghi đầy đủ từ adapter vào từng stage: tokens_prompt/completion, latency_s, finish_reason, cached, http_attempts, model_returned; unknown là null, không suy từ model yêu cầu hoặc điền 0. Header model_returned ban đầu null là hợp lệ; run_end tổng hợp `models_returned` từ stage, không viết lại header append-only. Chỉ ghi cấu hình không bí mật; không token, API key, Authorization.

### Không gọi LLM và loop

Các stage post/fallback/final có đủ **tất cả** call fields của addendum2 và giá trị null, đặc biệt cached=null, không False. Thêm call_state để phân biệt completed/no_response/blocked/not_called. Loop bị guard chặn không phải HTTP attempt: vẫn lưu attempted prompt/key/max_tokens ở riêng `attempt` để audit/replay, call fields null. Raw/retry/contract_repair thật có attempt + outcome; reset scope theo ca và hook chỉ fake giữ nguyên addendum4/5.

### Audit tất định

MỌI biến đổi tất định có tên, unit/path, before/after object snapshot blob + SHA-1 tính trước/sau thực, ordinal, reason. Gồm normalize_keys (before phải là object trước normalize), parse_contract, render_numbers tường minh, strip_foreign_code, insert_missing, grouping/merge, tidy, attach_codes, reliability/model câu, assemble_final, retry merge, restore_best và fallback khi thực sự thực hiện. Parse raw→object có audit raw input riêng và parsed output, không giả raw là object.

No-op nếu gọi vẫn ghi before=after hash hợp lệ; không chạy thì ghi skipped/reason, không hash rỗng. Audit của cùng state-domain liên tục (after trước = before sau); đổi domain/part phải khai `state_path`, input/output refs rõ, không ép hash toàn report bằng hash part. Từ blob độc lập kiểm lại từng hash, unit đúng trước retry phải giữ post-state, không dùng hash sau làm cả before/after.

### Conformance

Loader mới nhận rõ draft5 + đúng 5 addenda ghim hash và hash hai tài liệu fix này. Xuất effective config có nguồn mỗi quyết định và effective_sha1; không âm thầm bỏ addenda/overlay. Không phải viết lại mọi rule JSON: thực thi các override hữu hạn F3 strip/multicode, enums, null fields, evaluator pin, loop scope, delivery/guard như khai trước. Config default max_rounds/max_tokens/contract_repair lấy spec, không literal fallback. Nếu nguồn cùng tham số mâu thuẫn (vd retry=2 vs resources default=2 bị sửa khác nhau) phải từ chối, không chọn ngầm.

Test giả thay giá trị hai chỗ nhất quán trong bản spec tổng hợp để chứng minh đọc từ spec; chỉ test conformance, không đổi release spec. Override explicit không khớp spec bị từ chối ở release, fake test phải ghi test_override. Prompt/validator vẫn theo cùng effective spec, F3 vẫn đúng hàm khoá. Chưa đạt AC1 toàn bộ chỉ vì conformance test qua.

## 5. R4 — Ghim dependency closure VÀ binding evaluator

Không giải quyết bằng chèn sys.path rồi hy vọng. Dev2 cung cấp runtime cô lập có pin manifest **mới**, kiểm toàn SHA-1 nguồn địa phương cần nạp (imports trực tiếp/transitive/dynamic), qualified file origin, binding thực sau import và trước/sau tính điểm. Reporter C c67e7e1f và Specialist pipeline1b be42c512 bắt buộc; không cây macadhd thay Specialist. Manifest nguồn là allowlist, không tự chấp nhận source hash tại runtime bằng cách ghi lại hash vừa thấy.

Gói nguồn mix được khai rõ: reporter từ pipeline1c; Specialist, schemas, mechanism, scripts/_bench và closure từ pipeline1b_choi_only theo dependency audit. Mọi file hỗ trợ thực cần lấy phải ghim hash trước scoring; nếu không tương thích thì BLOCK kỹ thuật, không lấy bản khác cho chạy qua. Mã mới stdlib; evaluator lịch sử chỉ dùng thư viện đã có trong môi trường dự án, không cài lại pydantic hay gói nào. Ghim origin/version/distribution metadata của dependency ngoài dự án và Python, khai inventory closure; không gọi bản historical schema là dependency mới.

Phải kiểm `nguon_1b.evidence_pack/fmt_value/meaning_of/DIRECTION` thực thuộc reporter C đúng; các hàm/constants Specialist mà reporter import thực là từ Specialist ghim; `eraser_1b.AGENTS/fit_agent`, `scripts._bench.feature_columns/AGENTS`, schemas, các binding D/N/E/EC ở Gate 1/2/3 đúng graph. Module file đúng mà function bị preload/monkeypatch sai vẫn fail.

`load_modules` in-process mới từ chối contaminated namespace/binding không hợp lệ, không đẩy/xoá sys.modules của caller để che lỗi. Entry scoring khuyến nghị subprocess sạch, -B, environment/path allowlist; parent contaminated không được ảnh hưởng worker. Parent phải nhận attestation đầy đủ và reject worker thiếu pin/binding. Cả clean thành công lẫn contaminated từ chối/cô lập là test bắt buộc. Không sửa evaluator đóng băng; không đổi regex/metric. Gate2/3 dùng cùng pin runtime trước scoring; phần P6/baseline đang dở không tự được nghiệm thu trong G2 fix.

## 6. R5 — Mọi câu/mọi field; fact→span→sentence→source

Record provenance phủ mọi string leaf không rỗng của delivered ClinicalReport, kể cả summary (từ integrated_rationale), uncertainty, recommendation, interventions.* (focus_area/reason/suggested_action/priority), profile, next_steps, evidence.* strings, domain/agreement/model/source và error/warning strings nếu có. Trường prose phân câu theo spec split; fragment không có dấu câu vẫn một đơn vị. Categorical/metadata fields cũng có span/source, gắn role metadata, không biến thành fact hay thêm metric. Object/list rỗng không tạo câu. Unknown textual field vẫn phải có provenance, không âm thầm bỏ.

Mỗi entry có JSON pointer field_path, ordinal trong leaf, start/end codepoint, exact substring SHA-1, source llm|code|template, role, origin part/stage; giữ section/index cũ như alias chỉ để đọc. Các substring không gồm whitespace biên; offset chỉ vào đúng leaf cuối, không toàn item. Duplicate sentence cùng hash khác path/offset có id khác. Không fuzzy match hoặc tìm substring đầu tiên để chọn nguồn. Nháp trước validator và nháp cuối trước fallback cũng có provenance snapshot, đủ E2b/E-CONF theo nguồn hiện hành.

Nguồn câu theo **người viết lời**: số/mã được code render trong câu LLM không biến toàn câu thành code. Câu network/reliability/boilerplate riêng do code; fallback/template là template; restore_best giữ nguồn bản được phục hồi. Không gộp hai câu khác nguồn làm một câu để rồi ưu tiên llm. Nếu thay đổi tất định làm join/split thì truyền lineage chính xác; không chứng minh được thì lỗi provenance và chặn E2, không tự điền llm.

Harness giữ NGUYÊN đầu ra Gate1 về số/order/kind/label/printed/expected/why. Bổ sung span attribution bằng trace shadow chỉ ghi vị trí trong item gốc; không cắt item thành từng câu rồi chấm lại vì có thể đổi cites/context. Mỗi fact có fact_id, span(s), sentence_id(s), sentence_source, fact_source, branch. Pair/range/rank/phase/link/direction dùng đúng matcher/nhánh evaluator; cite có thể tham chiếu nhiều occurrence/câu (item-level dedup của evaluator phải giữ).

E2 chính vẫn chỉ direction branch=word và link, câu llm; S/NS/UK riêng, UK không gộp NS. Với v6 fact rank và direction branch=rank **fact_source=code** theo draft5, dù sentence_source=llm; baseline giữ nguồn câu baseline. Word/unknown theo nhánh thực (equal-value/không quyết được không tự gọi word). Mixed item tuyệt đối không là nguồn thay cho câu. Fact spans không xác định duy nhất phải liệt kê ứng viên, attribution_status=ambiguous/missing, **chặn tính E2 của artifact**, không bỏ fact hoặc giảm mẫu số cho đẹp; researcher xử lý trước scoring.

E1 vẫn per_claim_source từ claim (không thay bằng share câu). Việc thêm provenance không mở rộng Gate1 sang trường tự do: E-CONF vẫn thước tuân thủ chưa xác thực, không factuality semantics.

## 7. Ma trận test khai trước (test độc lập trước implementation)

Mỗi dòng cần assertion positive VÀ negative, fixture độc lập không dựa helper production để tính expected. Dùng thư mục mới trong `/tmp/opencode/`; không biến đổi snapshot/corpus thật. Mọi kết quả fail được lưu.

| ID | Positive/success bắt buộc | Negative/adversarial bắt buộc | Test owner |
|---|---|---|---|
| R1-A | Canonical object reorder trùng; UTF-8/list/null/nested; reporter hash = recorder = replay | list reorder, string whitespace, 1 vs 1.0 lệch; NaN/non-string keys bị reject; raw khác whitespace phải khác hash | dev2 Reporter; dev1 obs |
| R1-B/R2-A | Production replay end-to-end clean, retry sửa được, S3 claim fallback, S1a/S1/S2 full fallback, unavailable, contract repair success/failure, code_error | report sửa một field/status/error lệch; unused/extra/reorder call, prompt/max_tokens sai; xoá cache mà replay vẫn qua; callback không được gọi khi preverify fail | dev1 |
| R2-B | Đủ từng role blob + sealed record ĐẠT/TRÙNG | Lần lượt missing VÀ corrupt prompt/raw/parsed/draft/pack/board/report/candidate/audit-before/audit-after, kể cả blob không được callback đọc; thiếu reference bắt buộc; filename/hash/path traversal; thay blob giữa pre/postverify | dev1 |
| R2-C | Nhiều ca có seq/count/version đúng | truncated JSONL/footer, unclosed, header/footer seal drift, duplicate ca/end, stage ngoài ca, seq/count sai, source/spec pin drift; unsupported legacy không TRÙNG | dev1 |
| R3-A | raw pretty JSON/fence/CRLF/Unicode/prefix giữ byte; parsed đúng; metadata copied | raw non-JSON, JSON scalar/list, empty content, invalid UTF-8, transport no-response; parsed đúng nhưng raw khác; metadata model/attempts mất; dict-only fake không được chứng nhận | dev2 |
| R3-B | Audit normalize/render_numbers/insert/group/tidy/attach/assembly/retry/restore/fallback có before-after đúng; no-op đúng | hash rỗng, before lấy sau normalize, bỏ step, chain sai, thêm số không ghi audit, sửa part vốn đúng ngoài target | dev2 |
| N-A | post/fallback/final mọi call key hiện diện=null; real call cached bool | cached=False ở no-call, thiếu key, stale metadata raw rò sang final; loop blocked không bị tính HTTP call | dev2 |
| R4-A | Clean runtime pin C+Specialist+closure+bindings; subprocess từ parent contaminated vẫn pin đúng | preload current reporter/macadhd Specialist/nguon/eraser; wrong schemas/mechanism/_bench; file hash đúng nhưng binding monkeypatch; import shadow path; worker attestation thiếu/sai; direct contaminated loader phải reject | dev1 |
| R5-A | Mọi leaf kể cả summary/interventions có spans/source, duplicate text hai nguồn hai path phân biệt | thiếu/corrupt/hash/span/duplicate provenance; câu không dấu câu; empty leaf; unknown field; sentence nguồn code bị gán llm | dev2 record; dev1 attribution |
| R5-B | Một item: câu llm word-direction/link + câu code network/reliability + câu template; rank code; giữ Gate1 labels/order | đảo thứ tự câu, cùng text lặp, nhiều fact/câu, nhiều mã/câu, match gần biên; câu code có NS không vào E2; rank trong câu llm không vào E2-word; ambiguity chặn artifact không im lặng bỏ | dev1 |
| C-A | Effective config đọc draft5+1–5; test sửa synthetic config nhất quán có hiệu lực; old-compatible constructors | missing/wrong addendum/hash, duplicate unknown override, config conflict, runtime override release sai; API/held-out gates/hook không bị vô hiệu | dev2 Reporter; dev1 harness |
| Q-A | F1 phải thực sự có error F1 đúng unit/code; citation từng câu; full null schema; replay từ blob production | mutants: strip E999 mà không emit F1; chỉ 1/2 câu có cite; vắng key/null=False; determinism chạy lại fake thay replay; OR assertion yếu | dev2 |

Test R4 không dựng nguồn ca thật. Test byte-equivalence adapter attribution dùng synthetic C/seq/report; chạy frozen extractor nguyên item so legacy columns từng field. Kiểm lịch sử 2298 dòng/Gate2/3 nếu cần vẫn task riêng do coordinator cho phép sau, không lén đọc held-out để tuyên bố đã qua.

## 8. Handoff và điều kiện rời vòng sửa

1. Coordinator thực sự khởi động **dev1 mới + dev2 mới**, không chờ phiên Claude cũ; chuyển đúng hai tệp này và nguồn ghim.
2. **Pha T, chỉ test**: dev1 viết test obs/replay/import/attribution vào `r6/g2fix_tests_dev1/`; dev2 viết test Reporter/raw/audit/provenance/config/assertion vào `r6/g2fix_tests_dev2/`. Được đọc INTERFACE hiện tại và spec này, KHÔNG đọc implementation mới phía kia. Dùng fake, tự dựng fixture, expected/mutants riêng; interface chưa có import phải báo pending, không coi skip là pass. Nộp hash test và danh sách assertion; coordinator chốt test trước cho cả hai.
3. **Pha I sau chốt T**: dev1 implementation Reporter + `g2fix_contract` (helper đúng định nghĩa, test hash do dev2 kiểm); dev2 obs/adapters/pin runtime/evaluator attribution + harness wrapper. Không sửa source/test cũ. Nếu interface phải đổi, quay researcher addendum mới trước sửa test/mã, không thương lượng kín.
4. Hai dev chạy test chéo và báo full commands, interpreter, stdout, số pass/fail/skip, hash source/test/fixture, coverage theo bảng. Test chủ sở hữu + selftest không thay independent acceptance. Không tự nới expected/auto-update golden để đạt.
5. Researcher **MARK mới** trên đúng source/dependency/test manifests mới + proof code cũ không đổi, chỉ sau test+mã đủ. Chốt hash mọi file mới và dependency closure, không chỉ *.py tầng đầu. Không MARK chỉ dựa số pass.
6. Reviewer độc lập kiểm lại R1–R5 và mục4 trên manifest mới, test production tích hợp; G2 vẫn đóng tới khi coordinator nhận kết luận đủ fix. Không ai trong vòng này tạo `R6_G2_PASSED`, `R6_HELDOUT_OK`, chạy API/P4/held-out.

### NEEDS_USER

Không có lựa chọn phương pháp mới được quyết ở đây. Nếu phải đổi E2 population/direction branch, bỏ fact ambiguous, đổi splitter làm thay unit khoa học, sửa Gate1 labels/regex/lexicon/acceptance, đổi F3 theo test, lấy Specialist khác, mở rộng factuality trường tự do, cài dependency, đổi model/arm/split/budget: **NEEDS_USER, dừng phần đó**. Thiếu pin/interface hoặc import không tương thích là blocker kỹ thuật để researcher/coordinator xử lý, không phải giấy phép đổi phương pháp.
